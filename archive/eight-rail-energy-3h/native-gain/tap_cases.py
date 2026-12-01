"""Two paid signal-only tap layouts on the same independent dense input sample."""
import json
from run_search import BASE,ROUTES,entry


def plan():
    op=dict(json.loads(BASE.read_text()),guide_slices=3,calls=3,seed=743119)
    tap=dict(fraction=.10,coupler_loss_db=.10,bypass_loss_db=.025,trim_control_mw_per_site=1.,extra_site_mm2=.25)
    cases={}
    for route,name,small,prog in zip(ROUTES,('low','place'),(.17,.26),(.14,.22)):
        cases[name+'-tap']=dict(study='coherent-tap',route=route,optical=op,tap=tap,
            soa=dict(signal_net_db=small,signal_program_net_db=prog,esat_pj=1.,nsp=2.5,
                     linewidth_enhancement=2.,internal_loss_db=.25,equivalent_flight_mm=2.35,
                     initial_signal_reference_pj=1.77*.10*10**(-.10/10)))
    return cases


if __name__=='__main__':
    for key,case in plan().items():entry(key,case)
