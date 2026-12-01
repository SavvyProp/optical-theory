"""Run paired full two-layer holds with independent destination/shutter electrode lengths."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
RESULT=HERE/'output_demux'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('baseline',type=int)
    p.add_argument('--mm',type=float,default=9.)
    p.add_argument('--width',type=float,default=53.6666666667)
    p.add_argument('--prop',type=float,default=.2)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--seed',type=int)
    p.add_argument('--calls',type=int)
    p.add_argument('--nodes',type=int)
    p.add_argument('--fraction',type=float,default=1.)
    p.add_argument('--trim-db',type=float,default=0.)
    p.add_argument('--guide',type=float)
    p.add_argument('--slot',type=float)
    p.add_argument('--extra-gain',type=float,default=0.)
    a=p.parse_args()
    source=next((HERE/'replay/settings').glob(f'{a.baseline}-*.json'))
    spec=json.loads(source.read_text())
    if a.seed is not None:spec['seed']=a.seed
    if a.calls is not None:spec['calls']=a.calls
    if a.nodes is not None:spec['system']['nodes']=a.nodes
    if a.guide is not None:spec['system']['length']=a.guide
    if a.slot is not None:spec['system']['slot_ps']=a.slot
    slug=f"{source.stem}-l{a.mm:g}-w{a.width:g}-p{a.prop:g}-a{a.fraction:g}-t{a.trim_db:g}-s{spec['seed']}-c{spec['calls']}-n{spec['system']['nodes']}"
    if a.guide is not None or a.slot is not None or a.extra_gain:
        slug+=f"-g{spec['system']['length']:g}-slot{spec['system']['slot_ps']:g}-e{a.extra_gain:g}"
    source_path=RESULT/'settings'/f'{slug}.json'
    result_path=RESULT/'results'/f'{slug}.json'
    source_path.parent.mkdir(parents=True,exist_ok=True)
    result_path.parent.mkdir(parents=True,exist_ok=True)
    spec['output'].update(destination_mm=a.mm,destination_width_ps=a.width,destination_guide_db_cm=a.prop)
    loss=3*(a.mm-spec['system']['gate_length'])*a.prop/10
    spec['system']['gain']+=a.fraction*loss+a.extra_gain
    spec['system']['output_extra_db']+=a.trim_db
    spec.update(name=slug)
    source_path.write_text(json.dumps(spec,indent=1)+'\n')
    if not result_path.exists():
        subprocess.run([sys.executable,'-B',str(HERE/'system_replay.py'),str(source_path),
                        str(result_path),'--workers',str(a.workers)],check=True)
    row=json.loads(result_path.read_text())
    print(slug,row['mean_total_fj'],row['one_stage_rms'],row['two_stage_rms'],row['worst_local_gain_db'],flush=True)

if __name__=='__main__':
    main()
