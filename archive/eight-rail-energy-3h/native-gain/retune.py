"""Recompile resident masks for representative loaded returns and move gain between the three amplifier banks."""
import argparse
import json
from run_search import BASE,ROUTES,entry


def plan():
    cfg=dict(json.loads(BASE.read_text()),calls=3,seed=743119)
    out={}
    for label,route in zip(('low','place'),ROUTES):
        def add(name,soa,**args):
            out[f'{label}-{name}']=dict(optical=dict(cfg,**args),route=route,soa=soa)
        # 1.79 pJ estimated from the 0.244 pJ signal-site mean on the low-route initial screen.
        # Initial brightness and splitter losses are unchanged. Price all 66 recompiled pump packets.
        e0=1.79
        add('profile',dict(signal_net_db=.15,initial_signal_reference_pj=e0))
        for front,net in [(4.,.42),(7.,.48),(9.5,.53)]:
            borrowed=dict(signal_net_db=net,signal_program_net_db=.15,
                          initial_signal_reference_pj=e0*10**((front-9.5)/10))
            add(f'signal-front{front:g}',borrowed,input_db=front,input_mm=.65 if front<=7 else .9)
        # Favorable saturated device and realistic phase/insertion stress, same source reference.
        strong=dict(signal_net_db=.48,signal_program_net_db=.15,initial_signal_reference_pj=e0)
        add('profile-5pj',dict(strong,esat_pj=5.))
        add('profile-5pj-phase',dict(strong,esat_pj=5.,linewidth_enhancement=3.,insertion_db=1.5,internal_loss_db=.5))
        # Lower row gain limits row amplification of ASE generated in 65 partial returns.
        for row,g in [(31.,.38),(34.,.32),(37.,.26)]:
            use=min(g,.21)
            add(f'partial-row{row:g}',dict(partial_net_db=g,partial_program_net_db=use),row_db=row,row_mm=3.8)
        dual=dict(signal_net_db=.42,signal_program_net_db=.15,initial_signal_reference_pj=e0*10**(-5.5/10),
                  partial_net_db=.35,partial_program_net_db=.20)
        add('both-retuned',dual,input_db=4.,input_mm=.65,row_db=34.,row_mm=3.8)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='*')
    a=p.parse_args()
    options=plan()
    for k in a.keys or options:entry(k,options[k])
