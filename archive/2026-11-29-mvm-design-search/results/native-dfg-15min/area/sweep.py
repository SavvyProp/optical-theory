"""Native-band Fourier DFG calendar, complete site reservations and coherent pump balance."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = ROOT / "results/multiplier-3h"
sys.path[:0] = [str(ARCHIVE / "post-window-width"), str(ARCHIVE / "semantic/sfg"), str(ROOT / "models")]
from fourier64_footprint import C_MM_PS, GEOMETRIES, GROUP_INDEX, delay_site
from interleaved_loops import clearance_calendar
from multiplier_area import assess_floorplan

NATIVE_PS = 40.
SETTLE_PS = 12.
MIN_LAP_PS = 320.
ACTUAL_GEOMETRY = {
    "archive_compact_routing": (2.2, .015, .25),
    "low_confinement_780_proxy": (1.47, .015, 1.),
    "large_radius_802_proxy": (1.47, .030, 5.5),
}


def timing(n, ranks, period, slack=0., extra_dump=0):
    h = math.ceil(n / ranks)
    occupied = NATIVE_PS * (1+(h-1)/n) + SETTLE_PS
    choices = []
    for q in range(h+1+extra_dump, int((period+1e-9)/(occupied+slack))+1):
        for p in range(math.ceil(MIN_LAP_PS*q/period-1e-12), q+1):
            if math.gcd(p,q)==1:
                choices.append((p*period/q, q, p))
                break
    if not choices:
        return None
    lap, q, p = min(choices)
    return dict(visits=h, grid=q, clearing_slots=q-h, pipeline_periods=p, lap_ps=lap,
                separation_ps=period/q, net_slack_ps=period/q-occupied, issue_ps=period,
                rank_rate_mvec_s=1e6/period, accumulation_latency_ns=(h-1)*lap/1000)


def floor(n, b, calendar, *, storage=True, layout="scalar", gname="nominal",
          pump_geometry="archive_compact_routing", shared_switch=False, cowound_pumps=False,
          pump_routing=None):
    """Independent controls per logical stream. Two-mode transport is costed separately."""
    g = GEOMETRIES[gname]
    mm = C_MM_PS/GROUP_INDEX
    l = 1 if layout=="scalar" else 2
    r = b*l
    if calendar['visits'] != math.ceil(n/r):
        raise ValueError("Calendar differs from logical lane count")
    coalesce = layout == "two_modes_shared_delay"
    if shared_switch and calendar['clearing_slots'] < 2:
        raise ValueError("Shared ring exchange requires an extra clearance phase.")
    if layout not in ("scalar","two_modes_separate_delay","two_modes_shared_delay"):
        raise ValueError(layout)
    stores = r if storage else 0

    def device(q, each):
        return dict(count=q, site_mm2_each=each, all_sites_mm2=q*each)
    devices = {
        "ppln":device(b,g.nonlinear_length_mm*g.nonlinear_site_width_mm),
        "data_and_idler_ring_gates":device((3 if shared_switch else 4)*r,g.gate_length_mm*g.gate_site_width_mm),
        "cyclic_register_gates":device(2*(r-1),g.gate_length_mm*g.gate_site_width_mm),
        "pump_flush_gates":device(stores,g.gate_length_mm*g.gate_site_width_mm),
        "native_packet_guard_gate":device(1,g.gate_length_mm*g.gate_site_width_mm),
        "native_output_shutter_gate":device(1,g.gate_length_mm*g.gate_site_width_mm),
        "output_broadband_gain_die":device(1,g.soa_site_mm2),
        "pump_band_add_drop_dichroics":device(2*r,g.wdm_site_mm2),
        "fundamental_native_mode_router_at_each_facet":device(2*r,g.wdm_site_mm2),
        "native_output_mode_conversion":device(1,g.wdm_site_mm2),
        "pump_return_filters":device(stores,g.filter_site_mm2),
        "final_native_band_filter":device(1,g.filter_site_mm2),
        "native_branch_and_pump_carrier_trims":device(r+stores,g.registration_site_mm2/3),
        "input_fanout_output_recombination":device(2*(r-1),g.tree_site_mm2/7),
        "coherent_pump_write_hold_couplers":device(stores,g.local_coupler_site_mm2),
        "guard_taps_terminations":device(1,g.monitor_dump_guard_site_mm2),
    }
    if l==2:
        # Mode packing and unpacking at both ends of each nonlinear body: one binary
        # two-mode assembly per band (pump, signal, idler) at each end.
        devices["guide_lane_mode_mux_demux"] = device(6*b,g.wdm_site_mm2)
    if coalesce:
        # Keep gates, trims, and pump injection independent. Combine only passive rails.
        devices["delay_lane_mode_mux_demux"] = device(2*(2+int(storage))*b,g.wdm_site_mm2)
    def rail(q,length,pitch=None,radius=None):
        if pitch is None:
            pitch,radius=g.delay_track_pitch_mm,g.delay_inner_radius_mm
        return dict(copies=q,mm_each=length,all_sites_mm2=q*delay_site(length,pitch,radius))
    rails=b if coalesce else r
    path=calendar["lap_ps"]*mm-g.nonlinear_length_mm-(1 if shared_switch else 2)*g.gate_length_mm
    delays=dict(native_data=rail(rails,path),native_orthogonal_idler=rail(rails,path-NATIVE_PS/n*mm))
    if shared_switch:
        delays["idler_release_matched_delay"] = rail(rails,NATIVE_PS/n*mm)
    nominal_pump_mm=calendar['issue_ps']*mm-g.nonlinear_length_mm-g.gate_length_mm-3.
    ng, pitch, radius = pump_routing or ACTUAL_GEOMETRY[pump_geometry]
    if pump_routing is None and pump_geometry=="archive_compact_routing":
        pitch,radius=g.delay_track_pitch_mm,g.delay_inner_radius_mm
    pump_mm = nominal_pump_mm*GROUP_INDEX/ng
    if storage:
        delays["pump_mask_train"] = rail(rails,pump_mm,pitch,radius)
        if cowound_pumps and rails>1:
            # Interleaved, distinct tracks share one bend core. Charge fixed end
            # equalization for the difference between inner and outer tracks.
            outer=math.sqrt(radius**2+rails*pitch*pump_mm/math.pi)
            turns=(outer-radius)/(rails*pitch)
            extra=math.pi*turns*pitch*rails*(rails-1)
            existing=delays["pump_mask_train"]
            existing.update(all_sites_mm2=delay_site(rails*pump_mm+extra,pitch,radius),
                            distinct_tracks=rails,equalization_track_mm=extra)
    q,rem=divmod(n,r)
    lengths=[q+int(j<rem) for j in range(r)]
    ends=[sum(lengths[:j]) for j in range(r)]
    for j in range(r):
        shift=ends[j]*NATIVE_PS/n
        length=(NATIVE_PS+2*shift)*mm if shift else NATIVE_PS*mm+2*g.gate_length_mm
        delays[f"cyclic_register_or_matched_bypass_{j}"]=rail(1,length)
    dev=sum(row['all_sites_mm2'] for row in devices.values())
    delay=sum(row['all_sites_mm2'] for row in delays.values())
    ledger=dict(devices=devices,passive_delays=delays,device_sites_mm2=dev,passive_delay_sites_mm2=delay,
                access_routing_and_separation_mm2=(dev+delay)*(g.routing_multiplier-1),
                photonic_allocation_including_bare_gain_dies_mm2=(dev+delay)*g.routing_multiplier)
    output=assess_floorplan(ledger)
    return dict(**output,ledger=ledger,layout=layout,n=n,physical_guides=b,logical_streams=r,
                issue_ps=calendar['issue_ps'],installed_gates=sum(x['count'] for k,x in devices.items() if 'gate' in k),
                guard_and_pump_filter_count=1+stores,logical_pump_slots_per_store=lengths,
                common_padded_visits=max(lengths),usable_masks=sum(lengths),
                pump_rail_mm_each=pump_mm if storage else None,pump_geometry=pump_geometry,
                cowound_pumps=cowound_pumps,shared_switch=shared_switch,
                native_waveguides_and_tooth_count=[b,2*n-1],calendar=calendar)


def return_drive(u, loss, reads):
    field=10**(-loss/20)
    return (1+(reads-1)*(1-u*field)**2)/(reads*(1-u*u))
    

def optimum(loss, reads):
    r=10**(-loss/20)
    c=(reads-1)/reads
    a=1+c*r*r
    return 2*c*r/(a+math.sqrt(max(0.,a*a-4*(c*r)**2)))


def loss_ceiling(u, reads, max_drive):
    """Max roundtrip dB for an admissible drive-energy fraction; None if infeasible."""
    if return_drive(u,0,reads)>max_drive:
        return None
    if reads==1 or u==0:
        return "unbounded"
    warm=(reads*max_drive*(1-u*u)-1)/(reads-1)
    required=(1-math.sqrt(max(0.,warm)))/u
    return -20*math.log10(required) if required>0 else "unbounded"


def calendar_scan(n,b,layout):
    r=b*(1 if layout=="scalar" else 2)
    h=math.ceil(n/r)
    nominal=(h+1)*(NATIVE_PS*(1+(h-1)/n)+SETTLE_PS)
    periods={nominal,1200.,2500.,6000.,(h+1)*(NATIVE_PS*(1+(h-1)/n)+SETTLE_PS+1.)}
    periods.update(range(math.ceil(nominal/5)*5,math.ceil(nominal*1.20/5)*5+1,5))
    for period in sorted(periods):
        cs=timing(n,r,period)
        if cs:
            yield cs


def write_csv(name,rows):
    with (HERE/name).open('w',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    report={}
    check=[]
    candidates=[]
    for n in (32,48,64,96,128):
        for b in (1,2,3,4,5,6,8):
            for layout in (["scalar","two_modes_separate_delay","two_modes_shared_delay"] if b==2 and n==64 else ["scalar"]):
                r=b*(1 if layout=="scalar" else 2)
                for cs in calendar_scan(n,b,layout):
                    x=floor(n,b,cs,layout=layout)
                    candidates.append(dict(n=n,physical_guides=b,logical_lanes=r,layout=layout,
                        rate_mvec_s=cs['rank_rate_mvec_s'],period_ps=cs['issue_ps'],lap_ps=cs['lap_ps'],
                        slack_ps=cs['net_slack_ps'],area_mm2=x["area_mm2"],input_to_last_visit_ns=cs['accumulation_latency_ns']))
                chosen={1:6000.,2:2500.,3:1600.,4:1200.,5:1000.,6:950.,8:1200.}[r]
                if n!=64: continue
                cs=timing(n,r,chosen)
                if not cs: continue
                h=math.ceil(n/r)
                archive=clearance_calendar(h,NATIVE_PS*(1+(h-1)/n),SETTLE_PS,period=chosen,db_cm=.03)
                assert abs(cs['lap_ps']-archive['roundtrip_ps'])<1e-8
                for mode in ACTUAL_GEOMETRY:
                    for storage in (True,False) if mode=="archive_compact_routing" else (True,):
                        k=f'{b}x{r//b}_{layout}_{chosen:g}_{mode}_{"resident" if storage else "fresh"}'
                        f=floor(n,b,cs,layout=layout,storage=storage,pump_geometry=mode)
                        report[k]=f
                        if storage and b>1:
                            report[k+'_cowound']=floor(n,b,cs,layout=layout,pump_geometry=mode,cowound_pumps=True)
                            exchange=timing(n,r,chosen,extra_dump=1)
                            if exchange:
                                report[k+'_cowound_shared_exchange']=floor(n,b,exchange,layout=layout,
                                    pump_geometry=mode,cowound_pumps=True,shared_switch=True)
                        if storage:
                            length=f['pump_rail_mm_each']/1000
                            for prop in (.5,2.,2.6,3.87,6.1):
                                for fixed in (.1,.2,.5):
                                    loss=fixed+prop*length
                                    for reads in (1,8,24,96,256):
                                        u=optimum(loss,reads)
                                        check.append(dict(design=k,passive_length_m=length,loss_db_m=prop,lumped_db=fixed,
                                            assembled_return_db=loss,reads=reads,u_opt=u,
                                            drive_fraction_opt=return_drive(u,loss,reads),
                                            drive_fraction_u072=return_drive(.72,loss,reads)))
    (HERE/'ledgers.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    write_csv('rate_area_sweep.csv',candidates)
    write_csv('return_sweep.csv',check)
    caps=[dict(u=u,reads=d,allowed_charge_fraction=e,assembled_loss_ceiling_db=loss_ceiling(u,d,e))
          for u in (.65,.72,.8,.85,.9) for d in (8,24,96,256) for e in (.2,.25,.33,.5,1.)]
    write_csv('pump_budget.csv',caps)
    print(len(candidates),'calendar and footprint points;',len(check),'coherent return points.')
    for k,f in report.items():
        if f['layout']=="scalar" and f['physical_guides']<8 and 'archive_compact_routing' in k:
            print(k,f['area_mm2'],f['installed_gates'],f['calendar']['net_slack_ps'])

if __name__=='__main__':
    main()
