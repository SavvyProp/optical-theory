"""Pre-registered spatial/rank, precision, source, and gain comparison on new chips and W draws."""
import argparse,datetime,hashlib,json
import numpy as np
from tile_packet import HERE,replay as direct
from iq_pair import replay as wide
from source_frontend import SourceTaper
from local_area import local
from loaded_fit import LoadedTaper
from taper_holdout import BASE
from frozen_physics import cases
from resident_tours import ResidentTaper
from fitted_slip import FittedSlip
from material_taper import MaterialTaper
from temporal_twin import TemporalTwin,geometry as layout_iq
from twin_slip import TwinSlip,geometry as layout_slip_iq
from temporal_study import panel
from twin_slip_panel import configs as folded
from serial_layout import unrolled
from stream_amp import StreamAmp

SEEDS=[(61271831,121163),(74510933,131193),(81598749,153349)]
def readrow(file,cond):
    return next(x for x in map(json.loads,(HERE/file).open()) if cond(x))
def specs():
    f={name:(c,cl) for name,c,cl in cases()}
    st={**BASE,'family':'taper','gate_mm':1.9,'pack':2,'strict_source':True,'return_calibration':'nominal'}
    for tag,b,g,nf,trim,R in [('matched',180000,28.5,1.,.22,96),('noise',320000,26.5,2.3,.42,96),('fresh',180000,28.5,1.,.10,1)]:
        c={**st,'loaded_epochs':0,'brightness':b,'gain':g,'nsp':nf,'deployment_trim_db':trim,'reads':R}
        yield 'A64-'+tag,c,SourceTaper,local(c),False
    c={**dict(f['fixed-slip M4K16 flat'][0]),'loaded_epochs':0,'return_calibration':'nominal','deployment_trim_db':.45}
    yield 'fold64-offline',c,FittedSlip,local(c),False
    c={**dict(f['modal 10 short aperture-legal'][0]),'loaded_epochs':0,'return_calibration':'nominal','deployment_trim_db':.55}
    yield 'CRT100-offline',c,MaterialTaper,local(c),False
    cb={**next(panel())[1],'strict_source':True,'samples':320,'cg_steps':10,'joint_epochs':0,'brightness':160000.,'gain':26.,'nsp':2.3,'image_conversion':.65,'image_slope':.12,'deployment_trim_db':.40}
    for tag,R,P,walk in [('resident',96,1,.20),('fresh',1,1,.20),('packed',96,2,.20),('head-walk',96,1,1.80)]:
        c={**cb,'clock_ps':224. if P==2 else 200.,'time_pack':P,'reads':R,'reservoir_interleave':P,'image_copies':P,'image_idler_walk_ps':walk}
        geo=layout_iq(c);c.update(issue_ps=geo['issue_ps'],issue_pattern_ps=geo['issue_pattern_ps'])
        yield 'time128-'+tag,c,TemporalTwin,geo,True
    cc=next(folded())[1]
    for tag,e,t,nf in [('offline',0,.65,1.6),('sim-loaded',1,.70,1.6),('noise',1,.75,2.3)]:
        c={**cc,'deployment_trim_db':t,'joint_epochs':e,'nsp':nf,'strict_source':True}
        yield 'wide-fold128-'+tag,c,TwinSlip,layout_slip_iq(c),True
    c={**st,'tours':3,'gain':26.,'brightness':100000.,'loaded_epochs':0,'deployment_trim_db':.30,'nsp':1.6,'return_calibration':'nominal','cg_steps':8,'coupler':.5,'reads':1,'pack':1}
    geo=local(c);geo.update(issue_ps=6400.,Gvector_s=1000/6400,useful_TOPS=2*64**2/6400,TOPS_mm2=2*64**2/(6400*geo['estimated_area_mm2']),blank_tours=1)
    yield 'tour64-fresh',c,ResidentTaper,geo,False
    z=readrow('pipeline-panel.jsonl',lambda x:'U8 lap550.0 p1 cadence80.0 fast0.9 fiber1000.0 alpha2.0'==x['case']);c={**z['result']['settings'],'trim':BASE['trim'],'deployment_trim_db':.32,'loaded_epochs':0,'return_calibration':'nominal'}
    yield 'chain64-fast',c,StreamAmp,z['layout'],False
    z=readrow('measured-pitch-panel.jsonl',lambda x:'100GHz K5 d1 g1 flat e1 edge0.75'==x['case']);c={**z['result']['settings'],'trim':.4,'deployment_trim_db':1.05,'loaded_epochs':0,'return_calibration':'nominal'}
    yield 'measured40-guard',c,LoadedTaper,z['layout'],False

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--group',choices=['core','wide','all'],default='all');args=ap.parse_args();ls=list(specs());group=args.group
    if group=='core':ls=[v for v in ls if not v[-1]]
    if group=='wide':ls=[v for v in ls if v[-1]]
    ldir=HERE/f'independent-{group}-lock.json'
    if not ldir.exists():
        ldir.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seeds=SEEDS,
            fixed_before_evaluation=True,selection_source='pilot rows, other matrix/device seeds',settings=[dict(label=l,config=c,layout=g,model=cl.__name__) for l,c,cl,g,w in ls]),indent=1))
    p=HERE/f'independent-{group}-holdouts.jsonl';done=set()
    if p.exists():done={(v['case'],v['seed']) for v in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for seed,dev in SEEDS:
            for lab,cc,cls,geo,wi in ls:
                if (lab,seed) in done:continue
                c={**cc,'device_seed':dev,'issue_ps':geo['issue_ps']}
                try:
                    with np.errstate(over='raise',invalid='raise'):
                        r=wide(c,seed,96,factory=cls) if wi else direct(c,seed,96,1,factory=cls)
                    json.dumps(r,allow_nan=False)
                except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
                out.write(json.dumps(dict(case=lab,seed=seed,device_layer_seeds=[dev,dev+1],utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=geo,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
