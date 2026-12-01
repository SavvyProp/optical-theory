"""Independent nsp=1.6/2.3 compressed-register optical readout validation."""
from dataclasses import replace
from fixed import reference,run
from weak import HERE
def candidates():
    for m,k,p,route,bus,tree,gain,trim,fit in [
        (2,64,4,'block','signal',.025,27.15,.32,'none'),
        (2,64,4,'travel','both',.01,26.75,.36,'scalar'),
        (2,64,4,'travel','both',.025,27.1,.30,'scalar'),
        (2,32,4,'travel','both',.025,26.75,.35,'none'),
        (2,128,8,'travel','both',.025,27.2,-.15,'scalar'),
        (2,128,8,'block','signal',.025,27.35,-.15,'scalar'),
        (4,64,4,'travel','both',.01,26.75,.22,'scalar'),
        (4,128,8,'travel','both',.01,27.15,-.20,'scalar'),
        (8,64,8,'travel','both',.01,27.15,-.20,'scalar')]:
        for nsp in (1.6,2.3):
            c=reference(m,k,p,route=route,common_bus=bus,tree_layer_db=tree,model_fit=fit,
                        fit_strength=.85,fit_target_db=.25,gain_db=gain,trim_db=trim,nsp=nsp)
            yield f'{m}x{k}p{p}-{route}-{bus}-{tree:g}-sp{nsp:g}',c
if __name__=='__main__':run(candidates(),HERE/'bus-independent-96.jsonl',96,2,51927)
