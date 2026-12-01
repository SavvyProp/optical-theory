"""Stage low-noise partial-return controls selected from analytic ASE and first full-stage results."""
import argparse
import json
from run_search import BASE,ROUTES,entry


def plan():
    cfg=dict(json.loads(BASE.read_text()),calls=3,seed=743119)
    src=BASE.with_name('00162-semantic.json')
    cases={'passive-meter':dict(study='passive-site-probe',optical=dict(json.loads(src.read_text()),calls=3,guide_slices=3))}
    for name,route in zip(('low','place'),ROUTES):
        # Test moderate rather than highest small-signal gain. The earlier +0.48 dB
        # signal circuit at 5 pJ had 24.9% first-stage error on the low-loss route.
        for net in ((.25,.33) if name=='low' else (.30,.38)):
            key=f'{name}-signal-5pj-net{round(100*net)}'
            cases[key]=dict(optical=cfg.copy(),route=route,soa=dict(signal_net_db=net,signal_program_net_db=.15,
                                                                 esat_pj=5.,initial_signal_reference_pj=1.77))
        for fg,rg,net in [(16.,29.,.15),(18.,26.,.15),(17.,29.,.22 if name=='low' else .30)]:
            op=dict(cfg,input_db=fg,input_mm=1.25,row_db=rg,row_mm=3.)
            label=f'{name}-partial-front{fg:g}-row{rg:g}'
            # Predict the loaded net, allowing ~0.03dB loss of trim at the brighter partial field.
            cases[label]=dict(optical=op,route=route,soa=dict(partial_net_db=net,partial_program_net_db=net-.03))
    return cases


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='*');args=p.parse_args();cases=plan()
    for key in args.keys or cases:entry(key,cases[key])
