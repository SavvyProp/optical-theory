"""First independently frozen decisions after schedule, router geometry and physical NF checks."""
import json,time
from dataclasses import replace
from fixed import reference,run
from weak import HERE,END
from ring import replay

def point():
    return reference(2,64,4,route='serpentine',common_bus='both',tree_layer_db=.025,gain_db=25.,
                  trim_db=.15,model_fit='scalar',fit_strength=.88,fit_target_db=.2,slot_ps=140.)
def variants():
    base=point()
    for nsp in (1.6,2.3):
        for R in (96,1):
            for photons in (180000,240000):
                yield f'serp128-nsp{nsp:g}-{R}R-{photons}',replace(base,nsp=nsp,reads=R,fresh_matrices=R==1,bright=photons)
    for kind,db,ed,margin,slot in [('finite10',1.4,10.,5.,160.),('finite33',1.4,33.,16.5,232.),('medium',2.5,10.,5.,160.)]:
        dl=(slot-140)*.299792458/2.2/10*.08;loss=(.30 if db>2 else .15)+dl
        yield f'serp128-{kind}',replace(base,read_gate_ps=ed,edge_ps=ed,read_margin_ps=margin,slot_ps=slot,
                         port_db=db,lap_db=loss,idler_lap_db=loss,exchange_db=.35 if db>2 else .2)
    yield 'serp128-no-matrix-calibration',replace(base,model_fit='none',trim_db=-.05)
if __name__=='__main__':run(variants(),HERE/'decision-a-96.jsonl',96,2,731087)
