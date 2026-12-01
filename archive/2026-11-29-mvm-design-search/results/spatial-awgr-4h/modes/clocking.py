"""Collision-check every encounter and each externally returned pump slot."""
import json,math
from dataclasses import asdict,replace
from fixed import reference,run
from weak import HERE,layout

def calendar(c):
    d=layout(asdict(c));B=c.pack_vectors;C=d['slots'];H=B*C
    if c.pack_pattern!='uniform':raise ValueError('Uniform pump cadence is required')
    inner=c.teeth//c.parallel;V=d['visits_per_guide']
    # The reserved exchange and clear ticks carry no nonlinear pump packet.
    actual=list(range(V))
    planned={};residues={}
    for v,lap in enumerate(actual):
        sim=[]
        for j in range(B):
            t=(j*C+lap*B)%H
            if t in planned:raise AssertionError((c,t,v,planned[t]))
            planned[t]=(j,v);sim.append(t)
        ordered=sorted(sim);delta=[(ordered[(a+1)%B]-ordered[a])%H or H for a in range(B)]
        if set(delta)!={C}:raise AssertionError('weight packet cannot return every uniform issue period')
        r=(lap*B)%C
        if r in residues:raise AssertionError('two different masks occupy one pump loop slot')
        residues[r]=v
    return dict(cycle_ticks_per_register_bank=H,equal_input_interval_ticks=C,per_guide_visits=V,
                distinct_resident_weights_per_guide=len(residues),pump_storage_length_ps=C*c.slot_ps/B,
                fraction_nonlinear_micro_slots_occupied=V/C,clear_and_exchange_slots=C-V,
                return_laps_before_reusing_a_signal_slot=B,per_slot_interval_ps=c.slot_ps/B,
                actual_encounter_laps=actual,weight_indices_per_pump_loop_micro_slot=[residues.get(i) for i in range(C)])

def configs():
    for m,k,p in [(2,32,4),(2,64,4),(4,64,8),(2,128,8)]:
        for bus in ('none','signal','both'):
            for data in [(1,96.),(1,120.),(1,140.),(2,192.),(2,240.),(3,288.),(4,384.)]:
                B,slot=data
                for propagation in (0.,.08):
                    # Same passive dB per centimetre. The 140 ps case defines
                    # 0.15 dB round trip; shorter/longer sites modify this price.
                    delta=(slot-140.)*.299792458/2.2/10.*propagation
                    c=reference(m,k,p,walk_ps=0.,slices=1,samples_per_tooth=4,min_samples=48,
                        pack_vectors=B,pack_pattern='uniform',slot_ps=slot,common_bus=bus,tree_layer_db=.025,
                        gain_db=27.1,trim_db=.38,lap_db=.15+delta,idler_lap_db=.15+delta)
                    name=f'{m}x{k}-p{p}-{bus}-B{B}-{slot:g}ps-{propagation:g}dBcm'
                    yield name,c
if __name__=='__main__':
    selected=list(configs())
    test=[dict(name=n,**calendar(c)) for n,c in selected]
    (HERE/'uniform-clock-checks.json').write_text(json.dumps(test,separators=(',',':'))+'\n')
    run(selected,HERE/'uniform-pilot.jsonl',8,1,55413)
