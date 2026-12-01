"""Price and propagate two simultaneous Fourier mask bands in each SFG guide.

The raw idler is separated into disjoint 3N−2-frequency bands. Each output
branch/band has a physical envelope-preserving register. Matched-band branch
sums are serialized by wavelength multiplexing the second band through a
dedicated static delay and feeding a single folded DFG accumulator.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from math import ceil, pi, sqrt
from pathlib import Path
import random
import sys
import time

from multiplier_area import DEFAULT_AREA_BUDGETS_MM2, FOURIER, assess_floorplan, density_objectives, fixed_area_metrics
from optimize_mvm import save_json, scalar
from run_native_area_search import Design, clock
from loaded_tradeoffs import capacity_nominees, review_front, widest_geometry_pools

sys.path.insert(0,str(FOURIER))
from fourier64_footprint import C_MM_PS, GROUP_INDEX, GEOMETRIES, delay_site, floorplan
from fourier64_register import field_windows
from interleaved_loops import clearance_calendar
from tapped_weight_bank import TappedWeightStage, case


@lru_cache(maxsize=2048)
def geometry(n, branches, period, m, resident, geometry_case="nominal"):
    lanes=2
    if n%(lanes*branches):
        raise ValueError("Each lane must hold an integral number of complete masks")
    h=n//(lanes*branches);g=GEOMETRIES[geometry_case]
    core=clearance_calendar(h,40+(h-1)*40/n,12,period=period)
    term=clearance_calendar(lanes*m,40,12,period=period)
    mm_ps=C_MM_PS/GROUP_INDEX
    # A tone only participates in the m visits assigned to its own band.
    # If a particular vector's immediate successor cannot be reached in time,
    # the same installed hold path serves a later vector with interleaved tones.
    active=(m-1)*term["roundtrip_ps"]
    min_hold=(g.nonlinear_length_mm+2*g.gate_length_mm)/mm_ps
    histories=max(1,ceil((active+min_hold+1.)/period))
    hold=histories*period-active
    timing=dict(width=n,branches=branches,issue_ps=period,weight_slots_per_branch=h,
        sfg_lap_ps=core["roundtrip_ps"],dfg_lap_ps=term["roundtrip_ps"],
        allow_idler_advance_ps=40/n,dfg_last_to_next_first_ps=hold,dfg_pump_histories=histories,
        sfg_guarded_packet_ps=40+(h-1)*40/n,sfg_slack_ps=core["net_slack_ps"],
        dfg_slack_ps=term["net_slack_ps"],dfg_band_offset_ps=m*term["roundtrip_ps"],
        dfg_active_depth=lanes*m,dfg_first_to_last_ps=(lanes*m-1)*term["roundtrip_ps"])
    # Common return, signal rail and DFG allocations use the physical B and h.
    # Replace the temporary single-band register lengths by actual band endpoints below.
    ref=floorplan(dict(timing,width=branches*h),g,resident_weights=resident)
    devices=ref["devices"]; delayed=ref["passive_delays"]
    def set_device(key,count,single):
        devices[key]=dict(count=count,site_mm2_each=single,all_sites_mm2=count*single)
    # Raw-band demux on each branch; both bands get one 2-gate phase
    # register. Narrow filters after each coherent sum select the central N.
    # Two distinct DFG tone lines are dropped and recombined on the pump rail.
    # Each weight memory filters its two masks before their common delay.
    regs=lanes*branches; stores=branches if resident else 0
    gate=devices["eo_gate_including_guard_and_register_selectors"]
    set_device("eo_gate_including_guard_and_register_selectors",
               gate["count"]+2*branches*(lanes-1),gate["site_mm2_each"])
    set_device("carrier_trim",regs,g.registration_site_mm2/3)
    set_device("mode_and_band_filter",stores*lanes+2*lanes,g.filter_site_mm2)
    set_device("band_mux_demux",branches + 1 + 2 + 2*stores,g.wdm_site_mm2)
    # One configurable coherent-fill coupler supports both cold launch
    # (full cross) and fixed-ratio hold. The DFG hold loss includes it.
    set_device("dfg_fill_variable_electrode",1,g.gate_length_mm*g.gate_site_width_mm)
    set_device("input_splitter_and_output_combiner",lanes+1,g.tree_site_mm2*(branches-1)/7)
    reg=delayed["cyclic_register_arms"]; old_reg=sum(sum(x) for x in reg["short_long_arm_lengths_by_branch_mm"])
    offsets=[((i+1)*h-1)*40/n for i in range(regs)]
    arms=[[t*mm_ps,(t+40)*mm_ps] for t in offsets]; new_reg=sum(sum(x) for x in arms)
    delayed["cyclic_register_arms"]=dict(copies=regs,short_long_arm_lengths_by_branch_mm=arms,
                offsets_ps=offsets,differential_ps=40.,min_wrapped_segment_ps=min(min(t,40-t) for t in offsets),
                all_sites_mm2=regs*4*g.delay_inner_radius_mm**2+4*g.delay_track_pitch_mm*new_reg/pi)
    length=timing["dfg_band_offset_ps"]*mm_ps
    delayed["second_idler_serialization"]=dict(copies=1,passive_mm_each=length,
        all_sites_mm2=delay_site(length,g.delay_track_pitch_mm,g.delay_inner_radius_mm))
    ref["passive_routed_length_mm"]+=new_reg-old_reg+length
    ref["long_delay_rail_length_mm"]+=length
    dev=sum(v["all_sites_mm2"] for v in devices.values()); delays=sum(v["all_sites_mm2"] for v in delayed.values())
    area=g.routing_multiplier*(dev+delays)
    ref.update(device_sites_mm2=dev,passive_delay_sites_mm2=delays,photonic_allocation_including_bare_gain_dies_mm2=area,
               access_routing_and_separation_mm2=area-dev-delays,equivalent_square_side_mm=sqrt(area))
    timing["serial_delay_propagation_db"]=length/10*.03
    timing["dfg_incremental_propagation_db_per_lap"]=term["extra_db_per_trip"]
    return timing,ref


def probe(c,seed,calls,kind,profile=None,matrix_profile="dense"):
    import numpy as np
    n=c.width; b=c.branches; lanes=2
    tic=time.monotonic()
    timing,fp=geometry(n,b,c.issue_ps,c.dfg_visits,c.resident)
    h=n//(b*lanes)
    ends=range(h-1,n,h)
    window=field_windows(1.5,.03,40.,samples=20*n,width=n,ends=ends).reshape(b,lanes,20*n)
    # Insertion for output-band separation and wavelength serialization;
    # nominal 0.3 dB covers these extra components in each lane. Charge the
    # longer second-band routing at the same 0.03 dB/cm as the core. The DFG
    # propagator already includes 0.08 dB+incremental delay for the second lane.
    extra=max(0.,timing["serial_delay_propagation_db"]-.08-timing["dfg_incremental_propagation_db_per_lap"])
    window*=10**(-.3/20); window[:,1]*=10**(-extra/20)
    def build(*args,**kwargs):
        return TappedWeightStage(*args,**kwargs,vector_period_ps=c.issue_ps,
                    dfg_pump_histories=timing["dfg_pump_histories"],weight_tap=c.tap if c.resident else 1.,
                    weight_reseed=32 if c.resident else 1,weight_storage_db=c.weight_loss_db,
                    pump_return_loss_db=.8,branch_window_transmission=window)
    fresh=kind=="fresh_matrix_panel"
    r=case(n,b,lanes,c.dfg_visits,c.gain_db,c.photons,c.slope,.70,.03,40.,.03,seed,matrix_profile,
           30.,30.,3.01,True,versions="fresh" if fresh else "same",calls=calls,streams=2,
           gain_margin_db=[c.margin_db,c.margin_db+.06],feedback_coupler=.78,stage_factory=build,
           probe_profile=profile)
    area=assess_floorplan(fp); rms=r["native_two_stage_weighted_rms"]
    area.update(fixed_area_metrics(n**2,1000/c.issue_ps,area["area_mm2"]))
    gain=min(q[0] for q in r["each_stage_heldout_gain_db_quantiles"])
    cfg=vars(c); digest=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:16]
    return dict(id=digest,config=cfg,seed=seed,calls=calls,kind=kind,heldout_probe_profile=profile,matrix_profile=matrix_profile,
        energy_fj_mac_each_stage=r["actual_each_stage_fj"],energy_fj_mac_worst_stage=max(r["actual_each_stage_fj"]),
        stage_electrical_rails_fj_mac=r["actual_stage_rails_fj"],two_stage_relative_field_rms=rms,
        minimum_projection_gain_db=gain,gain_shortfall_db=max(0.,-gain),
        fits_sampled_targets=bool(rms<=.1 and gain>=0),
        weak_model_fit_rms=r["weak_input_fit_error"],programmed_teeth=r["source_teeth"],
        source_span_thz=r["source_span_thz"],raw_idler_span_thz=(6*n-3)*.025,
        selected_teeth_per_band=n,compute_visits=b*h,useful_macs_per_sfg_visit=n*n/(b*h),
        matrix_spectral_norms=r.get("matrix_spectral_norms"),
        dfg_visits=lanes*c.dfg_visits,targeted_zero_field_rms=r.get("targeted_zero_field_rms"),
        targeted_zero_field_max=r.get("targeted_zero_field_max"),
        timing=timing,rate_gvec_s=1000/c.issue_ps,elapsed_compute_seconds=time.monotonic()-tic,
        finished_utc=clock(),**area)


def run(args):
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    deadline=datetime.fromisoformat(args.deadline_utc).timestamp()
    choices=[]
    budgets=tuple(getattr(args,"area_budgets_mm2",DEFAULT_AREA_BUDGETS_MM2))
    for n in (16,24,32,40,48,52):
        for b in (1,2,3):
            if n%(2*b):
                continue
            for m in (2,3,4,5):
                for per in (800,900,1000,1100,1250,1500,1800,2000,2250,2500,3000,4000):
                    for resident in (True,False):
                        try: t,f=geometry(n,b,per,m,resident)
                        except ValueError: continue
                        area=assess_floorplan(f)
                        area.update(fixed_area_metrics(n**2,1000/per,area["area_mm2"],budgets_mm2=budgets))
                        choices.append((Design(n,b,per,m,resident),area))
    save_json(root/"geometry.json",[dict(config=vars(c),**a) for c,a in choices])
    rng=random.Random(args.seed);done=[];pending={};seen=set();panel=set()
    wide_pools=widest_geometry_pools(choices,budgets)
    warm=[Design(48,2,1000,4,True,25.,100000,4.,.2,.3,.25),
          Design(48,1,2000,3,False,28.,140000,4.,.2,.1,.25),
          Design(32,1,1500,4,True,26.,140000,4.,.15,.1,.25),
          Design(48,2,1000,4,False,25.,100000,4.,.2,.1,.25)]
    warm=list(dict.fromkeys([rng.choice(pool) for pool in wide_pools]+warm))
    def choose():
        axis=rng.randrange(1+len(budgets))
        if done and (len(pending)+len(done))%3==0:
            searched=[r for r in done if r["kind"]=="search"]
            winners=sorted(searched,key=lambda r:(
                not r["fits_sampled_targets"],max(0,r["two_stage_relative_field_rms"]-.1)+
                max(0,-r["minimum_projection_gain_db"])/8,density_objectives(r)[axis],r["energy_fj_mac_worst_stage"]))
            if len(panel)%2 == 0:
                front=review_front(searched)
                rng.shuffle(front)
                winners=front+winners
            if len(panel)%3 == 0:
                winners=capacity_nominees(searched,budgets)+winners
            for r in winners:
                for kind,pr in (("independent_matrix_panel",None),("fresh_matrix_panel",None),
                                ("structured","one_hot"),("structured","cancel_one_output"),("structured","complex_iq")):
                    key=r["id"],kind,pr
                    if key in panel:continue
                    panel.add(key); return Design(**r["config"]),args.seed+11321,4 if kind=="fresh_matrix_panel" else 32,kind,pr
        while True:
            if warm:
                c=warm.pop(0)
                if not any(v==c or (v.width,v.branches,v.issue_ps,v.dfg_visits,v.resident)==(c.width,c.branches,c.issue_ps,c.dfg_visits,c.resident) for v,_ in choices):
                    continue
            else:
                cfg=None
                if wide_pools and rng.random()<.2:
                    cfg=vars(rng.choice(rng.choice(wide_pools))).copy()
                elif done and rng.random()<.45:
                    hist=rng.choices([r for r in done if r["kind"]=="search"],k=4)
                    winner=min(hist,key=lambda r:(not r["fits_sampled_targets"],
                           max(0.,r["two_stage_relative_field_rms"]-.1)+max(0.,-r["minimum_projection_gain_db"])/8,
                           density_objectives(r)[axis],r["energy_fj_mac_worst_stage"]))
                    if rng.random()<.5:
                        winner=rng.choice(review_front(hist))
                    cfg=winner["config"].copy()
                if cfg is None:
                    width=rng.choice((16,24,32,40,48,52))
                    cand=[x for x in choices if x[0].width==width]
                    c=min(rng.choices(cand,k=3),key=lambda x:density_objectives(x[1])[axis])[0]
                    cfg=vars(c).copy()
                axes=dict(gain_db=(24.,25.,26.,27.,28.,29.),photons=(100000,140000,180000,220000),
                    slope=(1.,4.,4.,4.),margin_db=(.08,.15,.23,.32,.42))
                if cfg["resident"]:axes.update(tap=(.1,.25,.4),weight_loss_db=(.1,.3,.8))
                for k in rng.sample(list(axes),rng.randint(1,3)):cfg[k]=rng.choice(axes[k])
                c=Design(**cfg)
            if c not in seen:
                seen.add(c);return c,args.seed,16,"search",None
    with (root/"trials.jsonl").open("x",buffering=1) as log,ProcessPoolExecutor(args.workers) as pool:
        while time.time()<deadline or pending:
            while time.time()<deadline and len(pending)<args.workers:
                job=choose();pending[pool.submit(probe,*job)]=job
            if not pending:break
            ready,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for f in ready:
                pending.pop(f);row=f.result()
                if budgets != DEFAULT_AREA_BUDGETS_MM2:
                    row.update(fixed_area_metrics(row["config"]["width"]**2,row["rate_gvec_s"],
                                                  row["area_mm2"],budgets_mm2=budgets))
                done.append(row)
                log.write(json.dumps(row,default=scalar,allow_nan=False,separators=(",",":"))+"\n")
            save_json(root/"status.json",dict(complete=False,updated_utc=clock(),geometry_schedules=len(choices),
                        measurements=len(done),passing_rows=sum(r["fits_sampled_targets"] for r in done)))
    save_json(root/"status.json",dict(complete=True,updated_utc=clock(),geometry_schedules=len(choices),
                measurements=len(done),passing_rows=sum(r["fits_sampled_targets"] for r in done)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--deadline-utc",required=True)
    p.add_argument("--workers",type=int,default=2);p.add_argument("--seed",type=int,default=472311)
    p.add_argument("--area-budgets-mm2",type=float,nargs="+",default=DEFAULT_AREA_BUDGETS_MM2)
    run(p.parse_args())
