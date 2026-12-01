"""Select from the completed native-gain screens, lock the weight program and test held-out inputs."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from run_search import ROUTES,entry
from summarize import read_results

HERE=Path(__file__).resolve().parent


def eligible(row):
    return (row['status']=='ok' and row['seed']==743119 and row['calls']==3 and
            (row['signal_net_db'] or row['partial_net_db']) and row['challenge']=='dense')


def category(row):
    return max(0.,row['rms1']/.16-1,row['rms2']/.24-1,(-.1-min(row['mingain1'],row['mingain2']))/1.)


def selected(rows):
    options={}
    for route in ROUTES:
        cand=[r for r in rows if eligible(r) and r['route']==route]
        if not cand:continue
        tag='low' if route==ROUTES[0] else 'place'
        for suffix,subset in [('1pj',[r for r in cand if r['esat_pj']==1]),('all',cand)]:
            if not subset:continue
            win=min(subset,key=lambda r:(category(r),r['fj_mac']))
            if win['case'] in (r['case'] for r in options.values()):continue
            options[tag+'-'+suffix]=win
    return options


def get_case(winner):
    return json.loads((HERE/'records'/(winner['case']+'.config.json')).read_text())


def tests(rows):
    option={}
    for label,w in selected(rows).items():
        c=get_case(w);a=c['optical'];min_gain=min(w['mingain1'],w['mingain2'])
        # Fixed programming trim comes from the screening sample only. Both independent matrices
        # in subsequent tests receive the same value. Large fixed mismatch is separately reported.
        trim=min(1.5,max(0.,.10-min_gain)) if min_gain<.10 else 0.
        anchor=dict(c,optical=dict(a,guide_slices=6,calls=4,seed=864139,mask_db=round(a['mask_db']+trim,3)))
        option[label+'-hold']=anchor
        cfg=deepcopy(anchor);cfg['optical'].update(guide_slices=3,calls=3,seed=923587)
        option[label+'-second']=cfg
        if w['esat_pj']==1:
            focus=deepcopy(cfg);focus['optical'].update(challenge='focus',calls=2)
            option[label+'-focus']=focus
            stress=deepcopy(cfg);stress['soa'].update(insertion_db=1.5,internal_loss_db=.5,nsp=3.5,linewidth_enhancement=3.)
            if 'initial_signal_reference_pj' in stress['soa']:
                stress['soa']['initial_signal_reference_pj']*=10**(-.25/10)
            option[label+'-device-stress']=stress
    return option


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('key',nargs='*');p.add_argument('--preview',action='store_true')
    a=p.parse_args();rows=read_results();print({k:v['case'] for k,v in selected(rows).items()},flush=True)
    option=tests(rows)
    if a.preview:print(*option)
    else:
        for k in a.key or option:entry('qual-'+k,option[k])
