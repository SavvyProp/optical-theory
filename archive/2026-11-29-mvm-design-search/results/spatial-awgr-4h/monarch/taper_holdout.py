"""Fixed independent tests of finite one-shot native encoding and pump calibration."""
import argparse,datetime,json
from pathlib import Path
from tile_packet import replay,HERE
from loaded_fit import LoadedTaper

BASE=dict(m=8,k=8,stride=15,samples=280,wrapper='circular',native_edge_ps=1.5,output_shutter_edge_ps=1.5,edge_ps=1.5,router_calibration=True,
  awgr_db=1.8,awgr_xt_db=-13,filter_style='butter',order=5,after_order=4,bwp=2.,pre_depth=1,post_depth=1,
  brightness=240000.,gain=27.5,trim=.45,steps=5,cg_steps=15,cg_extra_bins=6,ridge=.001,slope=.032,loaded_epochs=1,loaded_step=.65,
  nsp=1.,model_clear=True,reset_db=45.,train_vectors=12,reads=96,issue_ps=900.,max_coupling=3.)

def main():
    fn=HERE/'taper-fixed-holdouts.jsonl';done=set()
    if fn.exists():
        for line in fn.open():
            d=json.loads(line);done.add((d['case'],d['seed']))
    panels=[]
    for br,g,s,nf in [(240000.,27.5,.032,1.),(180000.,28.5,.032,1.),(240000.,27.5,.032,1.6),(240000.,27.5,.032,2.3),
                      (240000.,27.5,.008,1.),(240000.,27.5,.008,2.3),(180000.,28.5,.008,1.),(240000.,27.5,.032,1.)]:
        c={**BASE,'brightness':br,'gain':g,'slope':s,'nsp':nf}
        name=f'dense B{br} G{g} eta{s} nsp{nf}'
        key=(name,c,'dense','dense',96,2)
        if key not in panels:panels.append(key)
    for override,tag in [(dict(reads=1),'fresh'),(dict(reads=512),'512 reservoir'),(dict(awgr_db=2.7),'25GHz router IL'),(dict(pump_db=3.),'pump return 3dB'),(dict(pump_db=6.),'pump return 6dB'),(dict(lap_db=.35),'lap .35dB'),(dict(nsp=2.3,brightness=320000.,gain=26.5),'component retune'),(dict(samples=560,steps=8),'sample convergence'),(dict(input_vacuum=True),'data plus idler vacuum stress'),(dict(reset_db=30.),'clear 30dB')]:
        panels.append((tag,{**BASE,**override},'dense','dense',512 if tag.startswith('512') else 96,1))
    for w,x in [('identity','dense'),('orthogonal','dense'),('sparse','dense'),('rank-half','dense'),('householder','aligned'),('permutation','chirp-sign'),('rank-one','aligned'),('dense','row-sign'),('dense','weak')]:
        panels.append((f'{w} {x}',BASE,w,x,24,1))
    seeds=[12053717,50198734,71425349,62051710]
    with fn.open('a',buffering=1) as out:
        for idx in range(len(seeds)):
            for label,c,w,x,reads,streams in panels:
                if idx>1 and not label.startswith('dense B'):continue
                seed=seeds[idx]
                if (label,seed) in done:continue
                try:r=replay(c,seed,reads,streams,w,x,LoadedTaper)
                except (ArithmeticError,ValueError) as e:r=dict(failed=str(e),config=c)
                rr=dict(case=label,seed=seed,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),result=r)
                out.write(json.dumps(rr,separators=(',',':'),allow_nan=False)+'\n')

if __name__=='__main__':main()
