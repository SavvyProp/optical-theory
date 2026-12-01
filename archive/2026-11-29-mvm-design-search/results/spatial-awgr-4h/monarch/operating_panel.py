"""Independent matched, passive-inlet and fabrication-stressed operating points."""
import json,datetime
import numpy as np
from tile_packet import HERE,replay
from taper_holdout import BASE
from loaded_fit import LoadedTaper
from local_area import local


def panel():
    for reads in [1,96]:
        for epochs in [0,1]:
            for nf,B,G,name in [(1.,180000.,28.5,'faint'),(1.6,240000.,27.5,'medium'),(2.3,320000.,26.5,'component')]:
                for wrapper,il,xt in [('circular',1.8,-13.),('direct',1.8,-13.),('duplicate',1.8,-13.),('circular',2.7,-13.),('circular',1.8,-10.)]:
                    if reads==1 and (wrapper!='circular' or il!=1.8 or xt!=-13.):continue
                    c={**BASE,'family':'taper','brightness':B,'gain':G,'nsp':nf,'loaded_epochs':epochs,'reads':reads,'wrapper':wrapper,'awgr_db':il,'awgr_xt_db':xt,
                       'deployment_trim_db':.28,'pack':2,'gate_mm':1.9}
                    yield f'{name} R{reads} e{epochs} {wrapper} IL{il} XT{xt}',c,'dense','dense'
    for ph in ['unchirped','chirped']:
        for w,x in [('householder','aligned'),('householder','chirp-sign'),('permutation','chirp-sign'),('sparse','row-sign'),('rank-one','aligned'),('dense','weak'),('dense','very-weak'),('rank-half','dense'),('identity','dense'),('zeros','dense')]:
            c={**BASE,'family':'taper','brightness':240000.,'gain':27.5,'nsp':1.6,'deployment_trim_db':.28,'pack':2,'gate_mm':1.9}
            if ph=='chirped':c.update(rail_phase=np.pi/8,cross_phase=2*np.pi/8,spectral_phase=np.pi/8)
            yield f'{ph} {w} {x}',c,w,x

def run():
    path=HERE/'operating-holdouts.jsonl';done=set()
    if path.exists():done={(r['case'],r['seed']) for r in map(json.loads,path.open())}
    with path.open('a',buffering=1) as f:
        for seed in [59134771,88160157,67911133]:
            for name,c,w,x in panel():
                if (name,seed) in done:continue
                if seed==67911133 and ('e0 circular IL1.8 XT-13' not in name and 'R96 e1 circular IL1.8 XT-13' not in name):continue
                area=local(c);c={**c,'issue_ps':area['issue_ps']}
                calls=96 if w=='dense' and x=='dense' else 24
                try:
                    with np.errstate(over='raise',invalid='raise',divide='raise'):rr=replay(c,seed,calls,1,w,x,LoadedTaper)
                    json.dumps(rr,allow_nan=False)
                except (ArithmeticError,ValueError) as e:rr=dict(failed=str(e),settings=c)
                f.write(json.dumps(dict(case=name,seed=seed,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=area,result=rr),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':run()
