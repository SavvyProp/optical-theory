"""Reproducible all-stationary optical banks, measured fixtures and deck runner."""
import argparse,datetime,json,math
from pathlib import Path
import numpy as np
from banked_star import config,replay
from stationary_geometry import geometry
HERE=Path(__file__).resolve().parent
PROFILES={
    'nominal':dict(return_jitter_fs=3.,lap_phase=.006,isolation_db=50.,facet_offset=.25,facet_jitter=.03,terminal_s_leak_db=43.,
                   port_db=2.2,xt_db=20.,lap_db=.15,idler_db=.15),
    'locked':dict(return_jitter_fs=1.,lap_phase=.002,isolation_db=50.,facet_offset=.12,facet_jitter=.02,terminal_s_leak_db=43.,
                   port_db=2.2,xt_db=20.,lap_db=.15,idler_db=.15),
    'port-proxy':dict(return_jitter_fs=1.,lap_phase=.002,isolation_db=45.,facet_offset=.12,facet_jitter=.02,terminal_s_leak_db=43.,
                   port_db=3.6,xt_db=15.,lap_db=.23,idler_db=.23),
    'loss-proxy':dict(return_jitter_fs=3.,lap_phase=.006,isolation_db=40.,facet_offset=.4,facet_jitter=.03,terminal_s_leak_db=35.,
                   port_db=3.6,xt_db=15.,lap_db=.35,idler_db=.35),
}
def setup(h,L,F,g,pitch,profile,clock=None,gate=1.9,streams=None,opts=None):
    m=h*L;c=config(h,m,g,pitch,1,'uniform-walk');freq_samples=4*F
    c.update(clock_route='stationary-banks',native_lines=F,local_lanes=L,fs=freq_samples,fit_steps=3,fit_terminal=True,band_order=4,band_pad=8.,
             gain_db=26.5,trim_db=.30,sat_pj=70.,gate_length=gate,slices=4,model_target_db=.16)
    c.update(PROFILES[profile]);c.update(opts or {})
    c.setdefault('carry_native_tails',True);c.setdefault('physical_final_return',True);c.setdefault('output_shutter_er_db',30.)
    c.setdefault('last_signal_return_db',c['lap_db']);c.setdefault('last_idler_return_db',c['idler_db'])
    clock=(240. if pitch<18 else 160.) if clock is None else clock
    cand=[geometry(h,L,F,g,pitch,clock,gate,k,extra_visits=c.get('extra_visits',0),walk_bins=c.get('walk_bins')) for k in ([streams] if streams else range(1,9))]
    cand=[v for v in cand if v and v['schedule_ok'] and v['uniform_starts']]
    if not cand:raise ValueError('No collision-free uniformly spaced schedule at this clock.')
    gg=max(cand,key=lambda z:z['useful_TOPS'])
    if c.get('retime_extracted_guides',False):
        # Six-sigma intersite range, plus a local optical delay trim. In the
        # extracted branch this correction is traversed once for each vector.
        from bank_geometry import V_MM_PER_PS
        B=gg['physical_guides'];spread=6*gg['visits_per_guide']*np.hypot(c.get('as_built_common_fs',0.),c.get('as_built_idler_fs',0.))/1000
        sites=dict(gg['sites']);sites['extracted_branch_delay_trim']=B*(.060+.030*spread*V_MM_PER_PS)
        area=sum(sites.values());tops=gg['useful_TOPS']
        gg.update(sites=sites,area_mm2=area,intrinsic_TOPS_per_mm2=tops/area,installed_TOPS_50=math.floor(50/area)*tops,
                  installed_TOPS_100=math.floor(100/area)*tops,retime_extracted_guides=True,retimer_allocated_range_ps=float(spread))
    c.update(clock_ps=clock,nr_streams=gg['streams'],issue_ps=gg['issue_ps'])
    return c,gg

def cases(arg):
    out=[]
    for s in arg:
        h,l,f,g,p=s.split(',');out.append((int(h),int(l),int(f),int(g),float(p)))
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--cases',nargs='+',required=True);ap.add_argument('--profiles',nargs='+',default=['locked'])
    ap.add_argument('--calls',type=int,default=96);ap.add_argument('--reads',type=int,default=96);ap.add_argument('--seeds',nargs='+',type=int,default=[133787,910241,547019]);ap.add_argument('--streams',type=int,default=1)
    ap.add_argument('--kinds',nargs='+',default=['dense']);ap.add_argument('--probe',default='dense');ap.add_argument('--overrides',default='{}');a=ap.parse_args();path=HERE/(a.name+'.jsonl')
    old={tuple(q['index']) for ln in path.open() for q in [json.loads(ln)]} if path.exists() else set()
    for seed in a.seeds:
        for pf in a.profiles:
            for dim in cases(a.cases):
                for k in a.kinds:
                    index=(seed,pf,','.join(map(str,dim)),k)
                    if index in old:continue
                    row=dict(index=index,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                    try:
                        c,geo=setup(*dim,pf,opts=json.loads(a.overrides));row['geometry']=geo;c['device_seed']=147841+seed%8131;c['reads']=a.reads
                        q=replay(c,seed,a.calls,a.streams,k,a.probe);json.dumps(q,allow_nan=False);row['result']=q
                    except (ArithmeticError,ValueError) as exc:row['rejected']=str(exc)
                    with path.open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    vals=[(s['reused_core_fj'],s['full_rms'],s['min_local_gain_db']) for s in q['layers']] if 'result' in row else row.get('rejected')
                    print(index,vals,flush=True)
if __name__=='__main__':main()
