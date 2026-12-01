"""Shared terminated RF electrode and optical deskew on the stationary dense MVM."""
from dataclasses import dataclass, asdict
from itertools import product
import argparse
import json
from math import ceil
import numpy as np
from stationary_edge import HERE, OPA, setup, measure
from physical import delay_area

@dataclass(frozen=True)
class Electrode:
    length: float
    vpi_length: float = 22.
    group: int = 1
    skin: float = .26     # dB per cm per sqrt(GHz)
    dielectric: float = .008  # dB per cm per GHz; scenario
    bw: float = 110.      # source low-pass corner in GHz
    efficiency: float = .65
    vlimit: float = 8.    # peak on the matched source line, V
    nrf: float = 2.23
    nopt: float = 2.20
    pitch_extra: float = .5
    prop_db_cm: float = .15
    desired_ramp: float = 3.2
    ridge: float = .024
    preemphasis: bool = True

def pulse(q,k,width):
    # Each RF line visits k EO sections, all scheduled alike after deskew.
    # Time in ps, distance in mm, voltage incident on a matched 50-ohm line.
    dt=.125;ns=2048;t=(np.arange(ns)-ns/2)*dt
    f=np.fft.rfftfreq(ns,dt);ghz=f*1000.
    loss=(q.skin*(1+1j)*np.sqrt(ghz)+q.dielectric*ghz)*np.log(10)/200.
    source=1/(1+1j*ghz/q.bw)
    H=[];z=(np.arange(32)+.5)*q.length/32
    for j in range(k):
        dist=j*(q.length+q.pitch_extra)+z
        prop=np.exp(-loss[:,None]*dist-2j*np.pi*f[:,None]*(q.nrf-q.nopt)*(z-q.length/2)/.299792458)
        H.append(source*q.length/q.vpi_length*prop.mean(axis=1))
    H=np.asarray(H)
    target=np.clip((width/2-abs(t))/q.desired_ramp+.5,0,1)
    tgt=np.fft.rfft(target)
    if q.preemphasis:
        spec=tgt*np.mean(H.conj(),axis=0)/(np.mean(abs(H)**2,axis=0)+(q.ridge*q.length/q.vpi_length)**2)
    else:spec=tgt*(q.vpi_length/q.length)
    drive=np.clip(np.fft.irfft(spec,n=ns),-q.vlimit,q.vlimit);swings=np.fft.irfft(H*np.fft.rfft(drive),n=ns)
    # Per-line timing offset is calibratable once for every source terminal.
    # Center common timing shift before extracting native switch-window quantities.
    out=[];left=t<0
    for s in swings:
        def cross(x):
            hits=np.flatnonzero((s[:-1]<x)&(s[1:]>=x)&left[:-1])
            if len(hits)==0:return None
            i=min(hits,key=lambda ix:abs(t[ix]+width/2));return t[i]+dt*(x-s[i])/(s[i+1]-s[i])
        lo,hi,mid=cross(.1),cross(.9),cross(.5)
        if None in (lo,hi,mid):return None
        out.append((s,hi-lo,mid+width/2))
    centers=[r[2] for r in out];delay=np.mean(centers)
    d=np.abs(t-delay);inside=d<(width/2-5.);outside=(d>width/2+5.)&(d<width/2+28.)
    power=[np.sin(np.pi*s*.5)**2 for s,_,_ in out]
    cross_loss=max(np.max(1-p[inside]) for p in power)
    off_leak=max(np.max(p[outside]) for p in power)
    return dict(wall_pj=float(np.sum(drive**2)*dt/50/q.efficiency),peak_v=float(np.max(abs(drive))),
                edge_10_90_ps=float(max(r[1] for r in out)),rf_center_spread_ps=float(np.ptp(centers)),
                equivalent_full_ramp_ps=float(max(r[1] for r in out)/.8+np.ptp(centers)),
                worst_cross_leak_power=float(cross_loss),worst_bar_leak_power=float(off_leak),
                source_terms=k,dc_vpi=q.vpi_length/q.length)

def platform(q,c,geo):
    h,F,B=geo['h'],geo['comb_teeth_per_native_rail'],geo['physical_guides'];T=1000/geo['pitch_GHz']
    # Load/release are two firings of one local electrode. The copied native
    # port and the final output shutter are each fired once separately.
    fire=[(B,2,geo['signal_window_ps']),(h,1,T),(h,1,T+2*c.get('restorer_read_margin_ps',0.))]
    total=area=delay_sum=longest=0.;terms=0;logs=[]
    for count,cycles,width in fire:
        full,rem=divmod(count,q.group)
        groups=[q.group]*full+([rem] if rem else [])
        step=(q.length+q.pitch_extra)*q.nrf/q.nopt
        longest+=(max(groups)-1)*step
        for group in set(groups):
            copies=groups.count(group);p=pulse(q,group,width)
            if p is None:raise ValueError('No full switching excursion on at least one section.')
            total+=copies*cycles*p['wall_pj'];terms+=copies;logs.append(p)
            # Pre- and post-section delays carry the optical data and align
            # external planes. Pump scheduling is aligned in off-chip fiber.
            area+=copies*2*sum(delay_area(j*step,1) for j in range(group))
            delay_sum+=copies*group*(group-1)*step
    margin=min(geo[x] for x in ('minimum_signal_guard_ps','minimum_idler_guard_ps','minimum_ingress_guard_ps','minimum_egress_guard_ps'))
    edge=max(p['equivalent_full_ramp_ps'] for p in logs);bad=max(p['worst_cross_leak_power']+p['worst_bar_leak_power'] for p in logs)
    return dict(driver_wall_pj_vector=total,rf_terminations=terms,deskew_area_mm2=area,deskew_optical_length_total_mm=delay_sum,
                longest_data_extra_mm=longest,extra_port_loss_db=longest*q.prop_db_cm/10,
                edge_ps=edge,guard_ps=margin,schedule_margin_ok=bool(margin>=edge+3),waveforms=logs,
                conservative_plateau_isolation_db=float(-10*np.log10(max(1e-12,bad))),
                added_latency_ps=longest*q.nopt/.299792458)
def run():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='rf-geometry');ap.add_argument('--optical',action='store_true')
    ap.add_argument('--clock',type=float,default=160.);ap.add_argument('--streams',type=int);ap.add_argument('--calls',default=12,type=int);ap.add_argument('--seeds',nargs='+',type=int,default=[595657])
    ap.add_argument('--groups',type=int,nargs='+',default=[1,2,4,8]);ap.add_argument('--lengths',type=float,nargs='+',default=[5.,8.,10.])
    ap.add_argument('--models',nargs='+',default=['regular','segmented','slow-light-projection']);a=ap.parse_args()
    base=json.loads((HERE/'pilot-stationary-edge-settings.json').read_text())['cases']['0'];h,L,F,g,pitch=base['site']
    out=HERE/(a.name+'.jsonl');done={tuple(r['id']) for r in map(json.loads,out.open())} if out.exists() else set()
    for seed,m,k,le in product(a.seeds,a.models,a.groups,a.lengths):
        key=(seed,m,k,le,a.calls if a.optical else 0)
        if key in done:continue
        row=dict(id=key)
        try:
            kw={'regular':dict(vpi_length=22.,skin=.69,bw=95.),'segmented':dict(vpi_length=23.,skin=.26,bw=110.),
                'slow-light-projection':dict(vpi_length=3.,skin=.55,bw=110.,nopt=3.8,nrf=3.84,prop_db_cm=.5)}[m]
            q=Electrode(le,group=k,**kw);c,geo=setup(h,L,F,g,pitch,'locked',clock=a.clock,streams=a.streams,gate=le,opts=base['opts'])
            available=geo['physical_delay_mm_per_guide']-le*(q.nopt/2.2-1.)
            if available<0:raise ValueError('Slow-wave switch exceeds the available optical lap length at this clock.')
            z=platform(q,c,geo);row.update(electrode=asdict(q),driver=z,base_geometry_mm2=geo['area_mm2'])
            if a.optical:
                if not z['schedule_margin_ok']:raise ValueError('RF transition plus clock allowance exceeds the available dark guard.')
                # Local switch/terminal models use the conservative measured envelope.
                # Residual cross leakage on the normally closed clear uses reset_db.
                # Any further coherent overlap from the actual time trace needs a layout replay.
                iso=z['conservative_plateau_isolation_db'];margin=max(1.8,z['edge_ps']/2)
                extra_lap=max(0.,le-1.9)*q.prop_db_cm/10
                c.update(lap_db=c['lap_db']+extra_lap,idler_db=c['idler_db']+extra_lap,
                         last_signal_return_db=c['last_signal_return_db']+extra_lap,last_idler_return_db=c['last_idler_return_db']+extra_lap,
                         port_db=c['port_db']+z['extra_port_loss_db'],edge_ps=z['edge_ps'],
                         output_shutter_ps=z['edge_ps'],restorer_read_margin_ps=margin,
                         reset_db=min(c['reset_db'],iso),output_shutter_er_db=min(c['output_shutter_er_db'],iso),
                         read_extinction_db=iso,gate_db=c['gate_db']+max(0.,le-1.9)*q.prop_db_cm/10)
                z=platform(q,c,geo);row['driver']=z
                r=measure(c,geo,OPA(**base['o']),None,base['d'],base['edge'],seed,a.calls,fit=base['fit'])
                for s in r['layers']:
                    s['including_RF_driver_fj']=(s['weight_pump_pj']+s['restoration_pj']+z['driver_wall_pj_vector'])*1000/r['n']**2
                row.update(result=r,combined_occupied_mm2=r['occupied_optical_mm2']+z['deskew_area_mm2'])
            json.dumps(row,allow_nan=False)
        except (ArithmeticError,ValueError) as exc:row['failure']=str(exc)
        with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':run()
