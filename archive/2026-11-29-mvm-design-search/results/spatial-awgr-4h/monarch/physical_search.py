"""Adaptive loaded design search. Every sample is an independent dense two-matrix replay.

Fixed-seed validation is separate. Families retain non-dominated weak/precision seeds
and periodically replace individual parameters with mutations of a retained setting.
"""
import argparse,datetime,gzip,hashlib,json,time,random
from pathlib import Path
import numpy as np
from material_tile import MaterialTile
from prefix_port import PrefixPort
from fir_terminal import FIRTile
from tile_packet import replay,Tile
from guard_line import GuardLine
from causal_tile import CausalTile
from finite_compile import JointCausalTile
from bus_tile import BusTile
from long_tile import LongTile

HERE=Path(__file__).resolve().parent
FACTORY={'base':Tile,'train':GuardLine,'causal':CausalTile,'fit':JointCausalTile,'bus':BusTile,'long':LongTile,'material':MaterialTile,'prefix':PrefixPort,'fir':FIRTile}


def options():
    common=dict(reads=96,port_db=.6,lap_db=.15,awgr_db=1.8,awgr_xt_db=-13.,pump_db=1.08,
                pitch=25.,steps=3,router_calibration=True,cap_gain=30.,sat_pj=30.,clock_ps=200.,
                brightness=180000.,slope=.032,nsp=1.,edge_ps=1.5,wrap_edge_ps=.5,
                output_shutter_edge_ps=.5,pre_shutter_edge_ps=.5,order=6,after_order=4,bwp=2.,
                gain=29.,trim=.3,den=13,extra=0,guard=0,device_seed=701)
    axes=dict(gain=[25.,26.5,27.5,28.,29.,29.5],trim=[.08,.2,.35,.5,.75],
              bwp=[1.,1.5,2.,3.,4.,5.],order=[3,4,6,8],after_order=[2,3,4,6],
              brightness=[90000.,130000.,180000.,240000.,320000.],
              spectral_phase=[0.,.43,1.2],post_bwp=[1.,2.,3.5,5.])
    result={}
    def put(name,fixed={},sweep={}):
        result[name]=dict(fixed={**common,**fixed},axes={**{k:v for k,v in axes.items() if k not in fixed},**sweep})
    for m,k,strides,pitch in [(8,8,[11,13,15,17],25.),(10,10,[11,13],25.),(12,12,[13,17,19],12.5),
                    (15,15,[16,17],12.5),(8,16,[9,11,13,15,17],25.),(6,12,[7,11,13,17,19],25.),(4,8,[5,9,11,13],25.)]:
        for nf,slope in [(1.,.032),(2.3,.032),(1.,.008),(1.6,.008)]:
            put(f'local train {m}x{k} slope={slope} nsp={nf}',dict(family='train',m=m,k=k,wrapper='circular',pitch=pitch,nsp=nf,slope=slope,cap=516),
                dict(stride=strides,edge_ps=[.5,1.5,3.],wrap_edge_ps=[.2,.5,1.],output_shutter_edge_ps=[.2,.5,1.],den=[11,13,17,23,31]))
    for wrapper in ['duplicate','circular','direct']:
        put('finite guarded '+wrapper,dict(family='causal',m=8,k=8,wrapper=wrapper),dict(stride=[11,13,15,17],pre_guard=['duplicate','direct'],post_guard=['duplicate','direct'],nsp=[1.,1.6,2.3],slope=[.008,.032]))
        put('finite fitted '+wrapper,dict(family='fit',m=8,k=8,wrapper=wrapper,cg_steps=5,pump_cap=256),dict(stride=[11,13,15],pre_guard=['duplicate','direct'],post_guard=['duplicate','direct'],cg_extra_bins=[0,2,5],ridge=[.0003,.001,.005],nsp=[1.,1.6,2.3]))
    for native in ['local','matched']:
        put('bus '+native,dict(family='bus',m=8,k=8,native=native,bus_pad=7.,awgr_db=1.8,mux_db=1.8,demux_db=1.8),dict(stride=[11,13,15,17],bus_order=[3,4,6,8],bus_pad=[4.,6.,9.,12.],wrapper=['duplicate','circular'],bus_wrapper=['causal','duplicate'],sat_pj=[15.,30.,60.],nsp=[1.,1.6,2.3],slope=[.008,.032],coarse_drift_rms=[0.,.005,.02]))
    put('physical long native',dict(family='long',m=8,k=8,wrapper='direct',clock_ps=280.),dict(stride=[11,13,15,17],period_count=[2,3,4,6],pulse_shape=['sin','hann','tukey'],nsp=[1.,1.6],slope=[.008,.032]))
    for m,k in [(8,8),(10,10)]:
        put(f'active guard-free bound {m}',dict(family='base',m=m,k=k,rx='circular',wrapper='circular'),dict(stride=[11,13,17] if m==8 else [11,13],nsp=[1.,1.6,2.3],slope=[.008,.032]))
    for m,k,s,ph in [(8,8,13,25.),(10,10,13,25.),(6,6,11,25.)]:
        for quality,nsp in [('idealnoise',1.),('componentnoise',2.3)]:
            put(f'material {m}x{k} '+quality,dict(family='material',m=m,k=k,stride=s,pitch=ph,wrapper='circular',nsp=nsp,slices=2,steps=4),
                dict(coupon=[dict(length_mm=L,segments=J,native_db_cm=.5,high_db_cm=1.,reset_native_db=.12,reset_high_db=.2,eta=5.6,reset_fraction_error=.02) for L in [5.,7.,9.,10.,12.] for J in [1,2,3]],material_tap=[.75,1.],isolation_db=[50.,65.,100.],wrap_edge_ps=[.2,.5],output_shutter_edge_ps=[.2,.5],edge_ps=[.5,1.5]))
    for m,s,P in [(8,13,2),(10,13,3),(6,11,2)]:
        put(f'causal native prefix {m}',dict(family='prefix',m=m,k=m,stride=s,wrapper='duplicate',native_copies=P),dict(outer_copies=[P,P+1,P+2],nsp=[1.,1.6,2.3],wrap_edge_ps=[.2,.5,1.5],output_shutter_edge_ps=[.2,.5,1.5]))
    for m,k,s in [(8,8,13),(8,8,15),(6,6,11),(4,8,9)]:
        put(f'compiled spectral stopband {m}x{k}s{s}',dict(family='causal',m=m,k=k,stride=s,wrapper='circular',pre_guard='direct',post_guard='direct',order=0,pre_shutter_edge_ps=0.),dict(guard=[4,8,15,m*s+k],den=[m,2*m+1,19,23,31],nsp=[1.,1.6,2.3],phase_loss_db=[.01,.05,.1],slope=[.008,.032],post_bwp=[2.,4.,6.,10.],output_shutter_edge_ps=[.2,.5,1.5]))
    for m,k,s in [(8,8,13),(8,8,17),(10,10,13)]:
        put(f'transversal terminal {m}x{k}s{s}',dict(family='fir',m=m,k=k,stride=s),dict(fir_style=['dirichlet','equiripple'],pre_depth=[1,2,3],post_depth=[1,2,3],fir_stage_db=[.15,.4,.8],fir_param=[.15,.45,.75],broad_width=[.8*k,1.1*k,1.5*k,2.*k],broad_order=[2,3,4],wrapper=['circular','duplicate'],nsp=[1.,1.6,2.3],slope=[.008,.032]))
    return result


def dimensions(c):
    m,k,s=c['m'],c['k'],c['stride'];f=(m-1)*s+k-1
    if 2*f+1>c.get('cap',256) or 2*f*c['pitch']/1000>6.5+1e-9:raise ValueError('Spectral budget')
    return max(256,2*f+2*k+24,(4*f+24) if c['family']=='bus' else 0)


def metric(row):
    a,b=row['stage'];e=a['core_fJ_per_MAC'];v=a['ratio_full_field_rms'];z=b['ratio_full_field_rms'];g=min(a['min_local_gain_db'],b['min_local_gain_db'])
    return e+180*max(0.,v-.10)+100*max(0.,z-.15)+10*max(0.,-.1-g)


def main(until,seed):
    end=datetime.datetime.fromisoformat(until).timestamp();start=time.time();rng=random.Random(seed)
    panels=options();names=list(panels);elite={p:[] for p in names};n=0;excluded=0
    files=['tile_packet.py','physical_search.py','guard_line.py','causal_tile.py','finite_compile.py','bus_tile.py','long_tile.py','crt_inlet.py','charts.py','material_tile.py','prefix_port.py','fir_terminal.py']
    sha={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in files}
    (HERE/'physical-v2-provenance.json').write_text(json.dumps(dict(start=start,until=until,seed=seed,panels=panels,sha256=sha),indent=2))
    z=gzip.open(HERE/'physical-v2-search.jsonl.gz','at',compresslevel=3)
    def save():
        summary={key:[dict(score=v[0],config=v[1],seed=v[2],metrics=v[3]) for v in elite[key]] for key in names}
        p=HERE/'physical-v2-state.tmp';p.write_text(json.dumps(dict(start=start,asof=time.time(),trials=n,excluded=excluded,elite=summary),indent=1));p.replace(HERE/'physical-v2-state.json');z.flush()
    while time.time()<end:
        name=names[n%len(names)];p=panels[name]
        c={**p['fixed'],**{k:rng.choice(v) for k,v in p['axes'].items()}}
        if elite[name] and rng.random()<.70:
            old=rng.choice(elite[name])[1]
            c.update({k:old[k] for k in p['axes'] if rng.random()<.73})
        n+=1
        try:
            c['samples']=dimensions(c);trial_seed=rng.randint(1,2**31-1);c['max_coupling']=3.
            with np.errstate(over='raise', invalid='raise',divide='raise'):
                r=replay(c,trial_seed,4,1,factory=FACTORY[c['family']]);score=metric(r)
            if not np.isfinite(score):raise ValueError('Nonfinite loaded score')
            metrics=[[v[p] for p in ('core_fJ_per_MAC','ratio_full_field_rms','min_local_gain_db')] for v in r['stage']]
        except (ArithmeticError,ValueError,np.linalg.LinAlgError) as e:
            excluded+=1
            if n%20==1:save()
            z.write(json.dumps(dict(t=time.time(),panel=name,config=c,excluded=str(e)))+'\n');continue
        z.write(json.dumps(dict(t=time.time(),trial=n,panel=name,score=score,config=c,result={k:v for k,v in r.items() if k!='settings'}),separators=(',',':'),allow_nan=False)+'\n')
        prev=next((i for i,v in enumerate(elite[name]) if v[1]==c),None)
        if prev is not None:score=(score+elite[name].pop(prev)[0])/2
        elite[name].append((score,c,trial_seed,metrics));elite[name].sort(key=lambda r:r[0]);del elite[name][5:]
        if n%20==1:save()
    save();z.close()
    (HERE/'physical-v2-completion.json').write_text(json.dumps(dict(start=start,finish=time.time(),trials=n,excluded=excluded,until=until),indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--until',required=True);ap.add_argument('--seed',type=int,default=12000431);a=ap.parse_args();main(a.until,a.seed)
