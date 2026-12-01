"""Build a machine-readable table and energy/precision plot from independently audited designs."""
import argparse
import csv
import math
from pathlib import Path

from multiplier_area import estimate_trial_area
from optimize_mvm import native_width, trial_density, trial_work
from refine_mvm import resources
from verify_mvm import properties,records


def category(row):
    c = row["config"].get("settings",row["config"])
    name = row["result"]["architecture"].lower()
    if c.get("charge"):
        return "Hankel, charge sum"
    if c.get("cyclic"):
        return "Circular SFG"
    if row["provider"]=="search_hankel":
        return "Hankel, optical sum"
    if "walk" in c:
        return "Mode-selective SFG"
    if "columns" in c:
        return "Column-tiled SFG"
    if "timed weight" in name:
        return "Returned weights"
    return "Row-packed SFG"


def summarize(paths,structured=None):
    panels = [{row["id"]:row for row in records(path)} for path in paths]
    stress = {}
    if structured:
        for row in records(structured):
            stress.setdefault(row["id"],{})[row["seed"]] = row["stress"]
    rows = []
    for key in sorted(set.intersection(*(set(p) for p in panels))):
        audited = [p[key] for p in panels]
        a=audited[0]
        r=a["result"]
        c=a["config"].get("settings",a["config"])
        _,slope,rate,span,batch=properties(a)
        parts=resources(a)
        rms=[p["result"]["rms"] for p in audited]
        e=max(p["result"]["energy_fj_mac"] for p in audited)
        visited=r["visits"]
        samples=r.get("matrix_count",0)*r.get("vectors_per_matrix",12)
        crest=[p["result"].get("inrange_crest_worst_code_regenerated_rms",
                               p["result"].get("inrange_crest_regenerated_rms",
                                               p["result"].get("inrange_crest_deterministic_rms"))) for p in audited]
        alignment=[p["result"].get("challenge_cases",{}).get("in_range_alignment",{}).get("rms") for p in audited]
        full=[p["result"].get("full_range_positive_relative_error",
                              p["result"].get("fullscale_positive_rms")) for p in audited]
        def maximum(vals):
            return max((x for x in vals if x is not None),default=None)
        common = stress.get(key,{})
        crest_common = maximum([v.get("worst_probe_relative_rms",v.get("relative_rms"))
                                for panel in common.values() for k,v in panel.items()
                                if k.startswith("in_range_code_")])
        work = trial_work(a)
        density = trial_density(a)
        packed = {f"{name}_in_{point['budget_mm2']:g}_mm2": value
                  for point in density["fixed_area"] for name, value in point.items() if name != "budget_mm2"}
        rows.append(dict(id=key,family=category(a),architecture=r["architecture"],**estimate_trial_area(r),
                         native_width=native_width(a),independent_coefficients=work,
                         useful_tops=density["useful_tops"],useful_tops_per_mm2=density["useful_tops_per_mm2"],**packed,
                         slope=slope,rate_gvec_s=rate,energy_fj_mac=e,energy_pj_vector=e*work/1000,
                         dense_rms_panel_A=rms[0],dense_rms_panel_B=rms[-1],worst_dense_panel=max(rms),
                         worst_dense_matrix=max(p["result"].get("rms_worst",p["result"]["rms"]) for p in audited),
                         inrange_code_crest_rms=maximum(crest),inrange_alignment_rms=maximum(alignment),
                         common_inrange_crest_rms=crest_common,common_structured_panels=len(common),
                         positive_full_scale_rms=maximum(full),guides=r["guides"],guide_visits=visited,
                         useful_mac_per_visit=work/visited,useful_tmac_s_per_guide=work*rate/(1000*r["guides"]),
                         signal_balanced_receivers=r["parts"].get("balanced_receivers",0),
                         additional_balanced_monitors=r["parts"].get("balanced_phase_monitors",0),
                         hold_cells=parts["hold_cells"],pump_field_coordinates=parts["pump_field_coordinates"],
                         teeth_per_pump=r.get("pump_teeth",r.get("spectral_teeth",r.get("teeth"))),
                         pump_span_thz=span,pump_pitch_ghz=r.get("pump_pitch_ghz",50.),
                         packet_ps=r.get("comb_envelope_ps",r.get("packet_ps",20.)),
                         input_headroom=c.get("input_headroom",r.get("signed_headroom",r.get("clip",3.))),
                         output_headroom=r.get("signed_headroom",r.get("clip",3.)),weight_reuse=batch,
                         vectors_per_panel=samples,source_boundary=r["boundary"]))
    return sorted(rows,key=lambda r:(-r["rate_gvec_s"],r["family"],r["energy_fj_mac"]))


def plot(rows,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    colors={"Row-packed SFG":"#23608a","Hankel, optical sum":"#ad4e28","Circular SFG":"#bf9230",
            "Hankel, charge sum":"#8b476e","Column-tiled SFG":"#4c7355","Mode-selective SFG":"#675688",
            "Returned weights":"#585b61"}
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.35),layout="constrained")
    eligible=[r for r in rows if r["rate_gvec_s"]==1 and r["weight_reuse"]==1 and r["pump_span_thz"]<=6.5]
    for ax,metric,title in zip(axes,["worst_dense_panel","common_inrange_crest_rms"],
                              ["Dense inputs, worse of two panels","Code-aligned near-cancellation probe"]):
        for family,color in colors.items():
            pool=[r for r in eligible if r["family"]==family and r[metric] is not None]
            if pool:
                ax.scatter([r["energy_fj_mac"] for r in pool],[100*r[metric] for r in pool],
                           s=[20+5*math.log2(1+r["guides"]) for r in pool],
                           color=color,alpha=.82,edgecolors="white",linewidths=.5,label=family)
        ax.axhline(10,color="#444",linestyle="--",linewidth=.85)
        ax.axvline(10,color="#444",linestyle="--",linewidth=.85)
        ax.set(xscale="log",yscale="linear" if metric=="worst_dense_panel" else "log",
               xlabel="Electrical energy (fJ/useful real MAC)",ylabel="Relative field RMS (%)",title=title)
        if metric!="worst_dense_panel":
            ax.set_yticks([5,10,20,50,100,200])
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda value,_:f"{value:g}"))
        ax.grid(True,which="major",alpha=.16)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=3,frameon=False,fontsize=8)
    fig.savefig(output,dpi=165)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panels",nargs="+",type=Path)
    p.add_argument("--csv",required=True,type=Path)
    p.add_argument("--plot",type=Path)
    p.add_argument("--structured",type=Path,help="common stress-only output from verify_mvm.py audit")
    a=p.parse_args()
    table=summarize(a.panels,a.structured)
    if not table:
        p.error("At least one configuration must occur in every panel")
    with a.csv.open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    if a.plot:
        plot(table,a.plot)
