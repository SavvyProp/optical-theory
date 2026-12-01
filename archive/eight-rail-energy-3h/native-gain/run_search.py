"""Run the matched trainable-cell native-gain sensitivities sequentially, resumably."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'run/configs/00091-semantic.json'
ROUTES=('integrated_low_loss_target','monolithic_place_spiral')


def plan():
    cfg=dict(json.loads(BASE.read_text()),calls=3,seed=743119)
    first={}
    for key,net in [('passive',(0.,0.)),('signal',(.15,0.)),('partial',(0.,.15)),('both',(.15,.15))]:
        for tag,route in zip(('low','place'),ROUTES):
            first[f'{tag}-{key}']=dict(optical=cfg,route=route,soa=dict(signal_net_db=net[0],partial_net_db=net[1]))
    for tag,route in zip(('low','place'),ROUTES):
        for name,soa in [('signal-5pj',dict(signal_net_db=.15,esat_pj=5.)),
                         ('signal-5pj-alpha3',dict(signal_net_db=.15,esat_pj=5.,linewidth_enhancement=3.)),
                         ('signal-strong',dict(signal_net_db=.20,esat_pj=1.))]:
            first[f'{tag}-{name}']=dict(optical=cfg,route=route,soa=soa)
    return first


def entry(key,case):
    probe=case.get('study')=='passive-site-probe'
    tapped=case.get('study')=='coherent-tap'
    folder=HERE.parent/'er-delay' if probe else HERE/('tap-controls' if tapped else 'records')
    folder.mkdir(exist_ok=True)
    config=folder/(key+'.config.json')
    if config.exists() and json.loads(config.read_text())!=case:
        raise ValueError(f'Case already exists with different parameters: {key}')
    config.write_text(json.dumps(case,indent=2)+'\n')
    out=folder/(key+'.json')
    if out.exists():
        return
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with (folder/(key+'.log')).open('w') as log:
        driver=folder/'probe.py' if probe else HERE/('tap_soa.py' if tapped else 'replay_gain.py')
        subprocess.run([sys.executable,str(driver),'--config',str(config),'--out',str(out)],
                       stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    print(key,json.loads(out.read_text())['status'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='*')
    a=p.parse_args()
    cases=plan()
    for key in a.keys or cases:
        entry(key,cases[key])
