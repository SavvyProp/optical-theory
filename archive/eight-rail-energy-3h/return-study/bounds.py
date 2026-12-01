"""Conservation, layout and grouped-clock bounds from the full charged replays."""
import json
from math import sqrt
from pathlib import Path
from statistics import mean
from reconcile import reconcile
from area import area_for_record

HERE=Path(__file__).resolve().parent
reference=reconcile(json.loads((HERE.parent/"qualification/physical-gauss6.json").read_text()))
alpha=10**(-reference["settings"]["return_db"]/10)
bound=[]
for s in reference["stages"]:
    m=s["raw_meter"]
    eta=s["ledger"]["delivery"]["weight_electric_to_optical"]
    scale=1000/(m["macs"]*eta)
    reads=96
    cold=m["weight_direct_optical_pj"]
    actual_cold=m["weight_source_optical_pj"][0]
    # Compare actual guide launch on each hot use with the immediately
    # preceding observed DFG residual from the same matrix/read-pump bank.
    hot_floor=mean(max(0.,a-alpha*b) for a,b in zip(m["weight_incident_optical_pj"][1:],
                                                     m["weight_exit_optical_pj"][:-1]))
    actual=(actual_cold+(reads-1)*mean(m["weight_source_optical_pj"][1:]))/reads
    floor=(cold+(reads-1)*hot_floor)/reads
    bound.append(dict(weight_fj_mac=actual*scale,ideal_lossless_coupler_floor_fj_mac=floor*scale,
                      maximum_coupler_saving_fj_mac=(actual-floor)*scale,
                      cold_direct_saving_fj_mac=(actual_cold-cold)*scale/reads))

area=area_for_record(reference)["cases"]["packed"]["occupied_mm2"]
site_delta=128*2.50*.11-256*.0381
result=dict(conservation_by_stage=bound,
            packed_site_scenario=dict(baseline_mm2=area,dual_mm2=2*area+site_delta,
                                      link_allowance_mm2=128*2.50*.11,removed_read_lands_mm2=256*.0381,
                                      tops_per_mm2=2*reference["rate_TOPS"]/(2*area+site_delta)),
            clustered_clock=dict(issue_superframe_ps=13400,offsets_ps=[0,100],
                                 ingress_dark_ps=100-2*1000/24,
                                 reference_native_edge_plus_margin_ps=reference["rf_driver"]["edge_ps"]+3,
                                 native_issue_average_ps=6700,exchange_cycles_per_guide_per_pair=66,
                                 added_site_energy_fj_mac_per_pj_per_switch_cycle=1000*128*66/(2*1024**2)))
temporal=HERE/"temporal-return-complete.json"
if temporal.exists():
    t=reconcile(json.loads(temporal.read_text()))
    proxy=mean(s["fj_mac"] for s in t["stages"])
    control=mean(s["fj_mac"] for s in reference["stages"])
    factor=result["clustered_clock"]["added_site_energy_fj_mac_per_pj_per_switch_cycle"]
    result["clustered_clock"].update(single_uniform_baseline_fj_mac=control,
                                     proxy_return_db=t["settings"]["return_db"],
                                     static_feedback=t["settings"]["feedback"],
                                     optical_and_native_rf_proxy_fj_mac=proxy,
                                     switch_energy_break_even_pj=(control-proxy)/factor,
                                     estimated_total_at_10pj_switch_per_cycle=proxy+10*factor)
    switch_path=HERE/"switch-network.json"
    if switch_path.exists():
        matrix=mean(s["ledger"]["parts_fj_mac"]["matrix_weight_pump"] for s in t["stages"])
        test=json.loads(switch_path.read_text())["results"]
        shaped=next(item for item in test if item["waveform"]=="third" and item["center_extinction_db"]==20.)
        surcharge=matrix*shaped["percent_more_matrix_source_vs_perfect_switch"]/100
        result["clustered_clock"].update(
            matrix_pump_surcharge_fj_mac_at_20db_shaped=surcharge,
            switch_break_even_pj_at_20db_shaped=(control-proxy-surcharge)/factor,
            estimated_total_at_10pj_switch_20db=proxy+surcharge+10*factor,
            scope="Optical two-slot proxy and separate switch scattering. Joint multi-slot native and amplifier propagation remains untested.")
        # ±Vpi/2 around quadrature. Coefficients 9/8 and −1/8 flatten
        # the window around its extrema. Vpi values are effective terminal
        # voltages including the response at each harmonic frequency.
        sweep=[]
        for v5,v15 in ((1.,1.2),(1.5,1.8),(2.,2.4),(2.5,3.),(3.,3.6),(4.,4.8)):
            pj_per_cycle=((9*v5/16)**2+(v15/16)**2)/(2*50*.65*5e9)*1e12
            sweep.append(dict(Vpi_5GHz=v5,Vpi_15GHz=v15,pj_per_site_cycle=pj_per_cycle,
                              switch_fj_mac=pj_per_cycle*factor,
                              total_with_20db_refill_fj_mac=proxy+surcharge+pj_per_cycle*factor))
        result["clustered_clock"]["terminated_wall_65pc_voltage_sweep"]=sweep
(HERE/"bounds.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
