"""Both native port captures, egress and guard splicer have finite optical edges."""
from dataclasses import replace
from fixed import reference,run
from weak import HERE

def seeds():
    for m,k,p in [(2,32,4),(2,64,4),(4,64,4),(2,128,8)]:
        for bus in ('none','signal','both'):
            for edge in (0.,3.,10.,20.,33.):
                for mode in ('active','passive'):
                    for factor in ([0.] if not edge else [.7,1.2]):
                        margin=edge*factor;slot=max(140.,max(80.,40+2*margin)+max(12.,2*edge)+4)
                        # Long routing changes the passive propagation loss and
                        # physical footprint under a common 0.08 dB/cm coupon.
                        delta=(slot-140)*.299792458/2.2/10*.08
                        c=reference(m,k,p,common_bus=bus,tree_layer_db=.025,
                                    edge_ps=edge or 1.5,read_gate_ps=edge,read_margin_ps=margin,read_extinction_db=40.,
                                    guard_device=mode,slot_ps=slot,lap_db=.15+delta,idler_lap_db=.15+delta,
                                    gain_db=27.4,trim_db=.32,walk_ps=0.,slices=1,samples_per_tooth=4,min_samples=48)
                        yield f'{m}x{k}-p{p}-{bus}-{mode}-{edge:g}ps-margin{factor:g}',c
if __name__=='__main__':run(seeds(),HERE/'splice-pilot.jsonl',8,1,28337)
