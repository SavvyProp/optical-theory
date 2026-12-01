"""Matched tunable, common register vs one pair of registers for each DFG arm."""
import json,math,time
from dataclasses import replace
from fixed import reference,run
from weak import HERE

def seeds():
    for dim in [(2,32,4),(2,64,4),(4,64,8),(2,128,8),(4,64,4),(8,64,8)]:
        for bus in ('none','both','signal','idler'):
            for loss in ((0.,) if bus=='none' else (.01,.025,.075)):
                for route in ('block','travel'):
                    m,k,p=dim
                    c=reference(*dim,route=route,tree_layer_db=loss,common_bus=bus,walk_ps=0.,slices=1,
                         gain_db=27.4,trim_db=.27,samples_per_tooth=4,min_samples=48)
                    yield f'{m}x{k}-p{p}-{bus}-{loss:g}-{route}',c

if __name__=='__main__':
    run(seeds(),HERE/'bus-pilot.jsonl',8,1,33187)
