"""Evaluate passive unrolling, genuine packet cadence, and fiber reservoir interleave."""
import datetime,json
import numpy as np
from tile_packet import HERE,replay
from taper_holdout import BASE
from serial_layout import unrolled
from stream_amp import StreamAmp


def configs():
    for L,lap,pack,cad in [(1,200.,2,0.),(1,200.,3,0.),(2,200.,2,0.),(2,200.,3,0.),(4,320.,4,0.),(8,550.,1,60.),(8,550.,1,80.),(8,550.,1,120.)]:
        for f,rt,alpha in [(0.,0.,0.),(.90,0.,0.),(.90,1000.,0.),(.50,1000.,2.),(.9,1000.,2.),(0.,1000.,2.)]:
            c={**BASE,'family':'taper','unroll':L,'clock_ps':lap,'pack':pack,'feed_issue_ps':cad,'gate_mm':1.9,'fiber_roundtrip_ps':rt,
              'return_calibration':'nominal','fast_fraction':f,'alpha_H':alpha,'deployment_trim_db':.2,'brightness':180000.,'gain':28.5,'nsp':1.6,'loaded_epochs':1,
              'link_loss_db':[.15 if t%L==L-1 else .1 for t in range(7)],'model_clear':L<8}
            yield f'U{L} lap{lap} p{pack} cadence{cad} fast{f} fiber{rt} alpha{alpha}',c


def run():
    p=HERE/'pipeline-panel.jsonl';done=set()
    if p.exists():done={(v['seed'],v['case']) for v in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for seed in [71831909,25409267]:
            for tag,c in configs():
                if (seed,tag) in done:continue
                if seed==25409267 and (c['alpha_H']==0. or c['fast_fraction']==0.) and c['fiber_roundtrip_ps']==0.:continue
                try:
                    geom=unrolled(c);c={**c,'issue_ps':geom['issue_ps'],'issue_pattern_ps':geom['issue_pattern_ps'],'reservoir_interleave':geom['fiber_mask_copies']}
                    with np.errstate(over='raise',invalid='raise'):r=replay(c,seed,96,1,factory=StreamAmp)
                    json.dumps(r,allow_nan=False)
                except (ValueError,ArithmeticError,RuntimeError) as e:r=dict(failed=str(e),settings=c)
                out.write(json.dumps(dict(case=tag,seed=seed,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=locals().get('geom'),result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':run()
