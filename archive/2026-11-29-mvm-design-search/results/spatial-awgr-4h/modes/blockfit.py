"""Low-parameter precompensation for repeatable spatial-block gain errors."""
from dataclasses import replace
from fixed import reference,run
from weak import HERE

def seeds():
    for m,k,p in [(2,64,4),(2,128,8),(4,64,4),(4,128,8),(8,64,8)]:
        for g in (25.,27.,29.):
            for method,rounds in [('none',1),('scalar',1),('block',1),('block',2)]:
                c=reference(m,k,p,route='serpentine',common_bus='both',tree_layer_db=.025,
                        gain_db=g,trim_db=.15,model_fit=method,fit_rounds=rounds,fit_samples=12,fit_group_teeth=8,
                        fit_target_db=.2,fit_strength=.88,slot_ps=160.,walk_ps=0.,slices=1,samples_per_tooth=4,min_samples=48)
                yield f'{m}x{k}p{p}-{g:g}dB-{method}-{rounds}',c
if __name__=='__main__':run(seeds(),HERE/'blockfit-pilot.jsonl',8,1,34089)
