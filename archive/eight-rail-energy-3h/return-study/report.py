"""One row per completed optical A/B or holdout; all rates count useful real operations."""
import csv
import json
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from area import area_for_record
from pricing_bridge import reprice_document


def main():
    columns=["file","scope","challenge","native_route","material","guide_mm","passive_signal_ps2_km","passive_partial_ps2_km","vectors_measured_per_stage",
             "vectors_per_matrix_load_global","vectors_per_issue","matrix_guides","external_weight_banks",
             "stage1_fj_mac","stage2_fj_mac","mean_fj_mac","stage1_rms_pct","stage2_rms_pct","stage1_gain_db","stage2_gain_db",
             "useful_TOPS","sustained_TOPS","packed_mm2","TOPS_per_mm2","sustained_TOPS_per_mm2","sustained_supply_W_per_stage","peak_DFG_W","peak_input_OPA_W",
             "peak_row_OPA_W","weight_fj_mac","input_pump_fj_mac","row_pump_fj_mac","RF_fj_mac","fixed_fj_mac",
             "all_reservoirs_cold_fj_mac","fresh_W_per_issue_continuing_amps_fj_mac","fully_warm_fj_mac"]
    files=[HERE.parent/"qualification/physical-gauss6.json",*sorted(HERE.glob("*.json")),
           *sorted((HERE/"single-parity").glob("*.json"))]
    all_rows=[]
    for path in files:
        r=json.loads(path.read_text())
        if not isinstance(r,dict) or r.get("status")!="ok" or len(r.get("stages",[]))!=2:
            continue
        if r.get("serial_pump") or r.get("temporal_proxy"):
            # These require either an extra high-band exchange switch or
            # additional OPA-pump routing outside the optical area inventory.
            continue
        r=reprice_document(r)
        s=r["stages"]
        if "pair" in r:
            pair=r["pair"]
            scope="same-W separate returns" if pair.get("independent_returns",False) else "same-W serial pump"
            meters=[m for stage in s for m in stage["lane_meters"]]
            probes=2*r["probe_pairs_per_stage"]
        else:
            scope="single vector"
            meters=[stage["raw_meter"] for stage in s]
            probes=r["settings"]["calls"]
        d=r["settings"]
        area=area_for_record(r)["cases"]["packed"]["occupied_mm2"]
        sustained=r.get("matrix_calibration",{}).get("sustained_rate_TOPS",r["rate_TOPS"])
        fj=mean(x["fj_mac"] for x in s)
        parts={k:mean(x["ledger"]["parts_fj_mac"][k] for x in s) for k in s[0]["ledger"]["parts_fj_mac"]}
        peaks=[w for m in meters for w in m.get("max_guide_pump_w_by_vector",[])]
        input_peaks=[m["input_cold_peak_pump_w"] for m in meters if "input_cold_peak_pump_w" in m]
        row_peaks=[m["row_cold_peak_pump_w"] for m in meters if "row_cold_peak_pump_w" in m]
        row=[str(path.relative_to(HERE.parent)),scope,r.get("pair",{}).get("workload",d["challenge"]),
             d.get("native_route_scenario") or "archived lump",d["material_card"],d["length_mm"],
             d.get("passive_signal_beta2_ps2_km",0.),d.get("passive_partial_beta2_ps2_km",0.),
             probes,r.get("global_vectors_per_weight_load",d["reads"]),
             2 if "pair" in r else 1,r["number_of_matrix_guides"],r.get("external_weight_banks",r["number_of_matrix_guides"]),
             s[0]["fj_mac"],s[1]["fj_mac"],fj,s[0]["whole_record_rms"]*100,s[1]["whole_record_rms"]*100,
             s[0]["min_local_gain_db"],s[1]["min_local_gain_db"],r["rate_TOPS"],sustained,area,r["rate_TOPS"]/area,sustained/area,
             fj*sustained*.0005,max(peaks,default=None),max(input_peaks,default=None),max(row_peaks,default=None),
             parts["matrix_weight_pump"],parts["input_pump"],parts["row_pump"],parts["rf_switches"],parts["fixed_bias_and_control"],
             *(mean(x["ledger"][k] for x in s) for k in ("first_fj_mac","fresh_matrix_fj_mac","hot_fj_mac"))]
        all_rows.append(row)
    with (HERE/"comparison.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(columns)
        w.writerows(all_rows)
    print(len(all_rows),"completed optical comparisons")


if __name__=="__main__":
    main()
