"""Independent full-cycle nonconjugating four-wave checks and RK4 consistency."""
import ast,datetime,json
import numpy as np
from tile_packet import HERE,replay
from fwm_stage import FWMStage,MIX


def verify():
    archive=HERE.parents[1]/'monarch-8x8-1h/local/bs_fwm.py';s=archive.read_text();t=ast.parse(s);src=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='mix');env={'np':np};exec(ast.get_source_segment(s,src),env)
    rng=np.random.default_rng(37);a=[np.ascontiguousarray((rng.normal(size=40)+1j*rng.normal(size=40))*.3) for _ in range(4)]
    ref=env['mix'](*a,.9,12,.7);MIX(40,*a,.9,.7,12);err=float(np.max(abs(ref-np.asarray(a))));assert err<1e-12
    (HERE/'fwm-kernel-certificate.json').write_text(json.dumps(dict(max_complex_error=err,seed=37,archive=str(archive.relative_to(HERE.parents[2]))),indent=1))

def main():
    verify();early=json.loads((HERE/'fwm-complex-early.json').read_text());base=early[-1]['config'];p=HERE/'fwm-complex-holdouts.jsonl';done=set()
    if p.exists():done={(r['case'],r['seed']) for r in map(json.loads,p.open())}
    with p.open('a',buffering=1) as f:
        for seed in [42813401,62017407]:
            for w,x in [('complex-dense','complex'),('dense','dense')]:
                for epi,sections,kerr,epochs in [(1.,1,0.,1),(1.,1,1.,0),(1.,3,1.,1),(3.,3,1.,1),(8.1923,3,1.,1),(8.1923,3,1.,0)]:
                    c={**base,'exchange_pJ':epi,'sections':sections,'kerr':kerr,'loaded_epochs':epochs,'deployment_trim_db':.32,'return_calibration':'nominal'}
                    tag=f'{w} / {x} E{epi} S{sections} Kerr{kerr} e{epochs}'
                    if (tag,seed) in done:continue
                    rr=replay(c,seed,96,1,w,x,FWMStage);f.write(json.dumps(dict(case=tag,seed=seed,result=rr,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
