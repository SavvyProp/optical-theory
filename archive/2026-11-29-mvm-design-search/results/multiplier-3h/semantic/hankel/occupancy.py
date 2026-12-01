"""Compute explicit one-guide schedules for stored pulses, travel time and independent columns."""
import json
from datetime import datetime,timezone
from math import ceil
import numpy as np
from reflectors import OUT,dense,program

def timeline(n,k,K,J,slot_ps,round_ps=320,verify=False):
    period=ceil(round_ps/slot_ps)
    assert 1<=J<=min(K,period)
    groups=[list(range(i,K,J)) for i in range(J)]
    total_visits=n*k*K
    largest_slot=max(i+(n*k*len(g)-1)*period for i,g in enumerate(groups))
    if verify:
        use=set()
        for i,g in enumerate(groups):
            last=-period+i
            for factor in range(n):
                for b in g:
                    for sub in range(k):
                        slot=i+(factor*len(g)*k+g.index(b)*k+sub)*period
                        assert slot not in use and slot-last>=period
                        use.add(slot);last=slot
        assert len(use)==total_visits and max(use)==largest_slot
    end_ns=(largest_slot*slot_ps+round_ps)/1000
    last_to_next=(n*k*max(map(len,groups))*period)*slot_ps/1000
    return dict(total_traversals=total_visits,finite_WX_latency_ns=end_ns,steady_repeat_ns=last_to_next,
              finite_vectors_per_ns=2*K/end_ns,steady_vectors_per_ns=2*K/last_to_next,
              steady_occupied_fraction=total_visits/max(1,n*k*max(map(len,groups))*period),
              output_macs_per_guide_transit=2*n/k,installed_guides_at_1gvec_s=ceil(last_to_next/(2*K)),
              physical_shape_pulse_instances=J,stationary_data_pair_wait_ns=(max(map(len,groups))-1)*k*round_ps/1000,
              simultaneous_programmed_frequencies_per_guide=2*n,source_independent_temporal_masks_per_ns=J/(period*slot_ps/1000),
              pulses_per_cohort=list(map(len,groups)))

def main():
    for n in (2,3,5):
        for K in (1,2,5,8):
            for e in (40,80,160,320):
                for j in range(1,min(K,320//e)+1):timeline(n,3,K,j,e,verify=True)
    rows=[]
    for n in (16,32,48,64,96,128,256):
        w=dense(n,261126)[0];_,_,vec,s,m=program(w,'dilation');nfac=len(vec)
        for k in (4,8,16):
            for K in (1,2,4,8,16,32):
                for slot in (40,80,160,320):
                    if n==256 and slot<80:continue
                    for J in range(1,min(K,320//slot)+1):
                        v=timeline(nfac,k,K,J,slot)
                        # Identical mask only within a logical pair cohort; J
                        # concurrent slots require J filled physical pulses.
                        T=.99*10**(-.8/10);slope=.032 if n<256 else .016
                        pulse=(np.pi/k)**2/slope
                        p=nfac*(J+(k*K-J)*(1-T))*pulse*1000/(.25*2*K*n*n)
                        # This is the cold budget for one W used on K packed pairs.
                        # No program electricity beyond waveform source is imputed.
                        rows.append(dict(width=n,real_columns=2*K,mask_microvisits=k,occupied_slot_spacing_ps=slot,
                             fixed_source_teeth=2*n,source_span_thz=(2*n-1)*(.025 if n<256 else .0125),
                             conditional_main_weight_fj_mac=p,stored_complex_field_coordinates=2*m*K,**v))
    result=dict(sequence=37,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='029/032/036',
       name="Interleaved factor-stationary W×X schedule with explicit occupancy, pulse replication and waiting loss exposure",
       construction="One guide has a 320ps pump return. With physical slot spacing S, choose J<=min(floor(320/S),K) separately filled shaped pump packets for K adjacent packed input pairs. Assign each cohort the positions i modulo J, advance its private pulse every 320ps, and let it complete all k visits on each column pair before programming the next QR mask. Distinct cohorts can coexist in the guide and advance independently. Each mask has exactly J cold physical fills and kK−J conditional top-ups; one pulse cannot be credited with serving an earlier colliding time slot. K=1 is modeled separately.",
       hypothesis="The earlier noninterleaved guide count can overstate installed waveguides when pulse walkoff is short enough to admit multiple packets in flight, but the saved guides cost real independent pump packets and faster source programming, and reduce same-pulse sharing when K is small.",
       falsifier="Build exact discrete slot trains at small widths and assert no guide entry conflicts, no pump reused before its complete round trip, and exactly n*k*K traversals. Report finite-WX latency, sustained useful vector rate per guide, installed guides at 1 Gvector/s, two-color data storage and per-cohort residence. Sweep 40–320ps admissible spacing instead of assuming bare transform duration equals safe slot spacing.",
       assumptions="A schedule/partial shaped-pump lower scenario, not a new gain or precision measurement. Packed inputs are independent signed-real columns under the same arbitrary W, two useful results per main evaluation. Fixed 2N optical source addresses remain while J simultaneous shaped temporal pulses imply separately stored amplitude/phase waveforms and temporal source updates. 320ps return, .8dB+1% usable-power loss, .032/pJ 25GHz/.016 at 12.5GHz and 25% wall; timing/cross-talk guard(s), static selectors, storage paths, output converter, restoration and bias remain separately qualified. Absolute rate uses coherent packets supplied at the stated cadence without dark gaps.",rows=rows)
    (OUT/'proposal-037.json').write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':main()
