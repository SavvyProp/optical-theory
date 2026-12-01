"""Share one passive delay and one coherent two-tone refill coupler across R and S."""

import argparse
import itertools
import json
import numpy as np

from dark_auxiliary_fwm import C_MM_PS, GROUP_INDEX, GEOMETRIES, HERE, delay_site
from dark_auxiliary_search import assumptions, save
from dark_single_gate import gate_area, streams


def floor(n,c,lap):
    f=gate_area(n,c,True)
    dev=f["device_sites_mm2"];d=f["passive_delay_sites_mm2"]
    g=GEOMETRIES["nominal"];mm=C_MM_PS/GROUP_INDEX;cs=2*c+1
    del dev["reference_gain_dies"]
    dev["reference_load_and_clear_selectors"]=g.gate_length_mm*g.gate_site_width_mm
    dev["reference_injection_couplers"]=g.local_coupler_site_mm2
    # Price 2 WDM transitions in addition to the previously booked
    # compound guide mux/demux. Filters remain separately accounted.
    dev["common_reference_WDM_combine_and_split"]=2*g.wdm_site_mm2
    dev["passive_relative_reference_phase_trim"]=g.registration_site_mm2
    d["two_reference_returns"]=0.
    refpassive=mm*lap-21.2-g.gate_length_mm
    d["one_common_two_tone_return"]=delay_site(refpassive,g.delay_track_pitch_mm,g.delay_inner_radius_mm)
    d["fixed_relative_reference_group_delay_trim"]=delay_site(3.,g.delay_track_pitch_mm,g.delay_inner_radius_mm)
    # Recompute all signal returns with one ring switch, retaining distinct
    # native/aux and accumulator rails. Match differential propagation on
    # the A/V rails. Ports other than these delays keep their original areas.
    for k in ("native_and_auxiliary","accumulator","extra_data_and_auxiliary_returns",
              "passive_time_equalization_after_gate_removal"):
        del d[k]
    ret=mm*lap-21.2-g.gate_length_mm
    d["single_switch_signal_returns"]=(cs-1)*delay_site(ret-mm*40/n,g.delay_track_pitch_mm,g.delay_inner_radius_mm)+delay_site(ret,g.delay_track_pitch_mm,g.delay_inner_radius_mm)
    base=sum(dev.values())+sum(d.values())
    f.update(area_mm2=base*g.routing_multiplier,extra_route_clearance_mm2=base*(g.routing_multiplier-1),
             lap_ps=lap,group_equivalent_passive_mm_available_per_signal_return=ret,
             switches=f["switches"]-1,gain_dies=f["gain_dies"]-2,
             reference_return="One two-tone single-slot passive ring. Two additional WDM transitions, "
             "two central-mode filters, one load/hold switch, one fixed coupler and independent scalar "
             "phase trims. Both residual complex reference amplitudes are propagated. Matched group "
             "delay and stable phase between the two reference frequencies remain assumptions.")
    return f


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("area","search","holdout","phase","kerr","global"))
    m=p.parse_args().mode
    if m=="area":
        x=[floor(64,c,lap) for c,lap in itertools.product((1,2,4),(320.,400.,480.))]
        save(HERE/"common-reference-area.json",dict(rows=x))
        raise SystemExit
    if m=="search":
        cases=(dict(channels=c,common_field_return=r,rf=f,trim_db=t)
               for c,r,f,t in itertools.product((1,2),(.50,.70,.83),(.55,.80),(.12,.24)))
    else:
        prior=json.loads((HERE/"common-reference-search.json").read_text())["rows"]
        cand=[r for r in prior if r["area"]["area_mm2"]<100.]
        good=[r for r in cand if r["minimum_sampled_projected_gain_db"]>=0 and r["native_two_stage_field_rms"]<=.10]
        preferred=[r for r in good if r["area"]["area_mm2"]<50.]
        chosen=min(preferred or good,key=lambda r:max(r["core_stage_fj_mac"])) if good else min(cand,key=lambda r:r["native_two_stage_field_rms"]+max(0.,-r["minimum_sampled_projected_gain_db"])/20)
        base={k:chosen["settings"][k] for k in ("channels","common_field_return","rf","trim_db")}
        if m=="holdout":
            cases=({**base,"seed":seed,"complex":iq} for seed,iq in itertools.product((261139,261143,261149),(False,True)))
        elif m=="phase":
            cases=({**base,"reference_phase_offset":j,"reference_db":loss}
                   for j,loss in itertools.product((0.,.01,.03,.08),(.3,1.5)))
        elif m=="kerr":
            cases=({**base,"reference_pair_leakage":spur,"cross_quartet":cross,"reference_pair_echo":echo}
                   for spur,cross,echo in itertools.product((.003,.02),(.0,.02),(False,True)))
        else:
            # Optical gain bias is fixed per stage here. This removes per-W
            # metrology from the fresh program's operating plan.
            cases=({**base,"seed":seed,"complex":iq, "fixed_native_trims":chosen["per_group"][0]["local_stages"]}
                   for seed,iq in itertools.product((261139,261143,261149),(False,True)))
    doc=dict(rows=[],complete=False);path=HERE/f"common-reference-{m}.json"
    for case in cases:
        a=assumptions(**dict({"width":64,"bright":.45,"returned":True,"crosstalk":.01,
                              "gain_quantile":.35,"calibrate":6,"residual_phase":.41,
                              "reference_phase_offset":0.,"seed":261127},**case))
        r=streams(a,40.,1,True,count=3,streams=3)
        r["area"]=floor(64,a.channels,320.)
        r["schedule_mvectors_s"]=1e6/(320.*(64//a.channels+1))
        r["schedule_scope"]="320 ps loop; native pulses plus full guard are <80 ps. Passive time budget excludes active guide and ring switch. Measured mode filter/guide delay, amplifier recovery and layout are needed."
        doc["rows"].append(r);save(path,doc)
    doc["complete"]=True;save(path,doc)
