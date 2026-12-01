"""Plot matched full-system measurements in energy–area coordinates."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent


def main():
    with (HERE/"system-comparison.csv").open() as f:
        data=list(csv.DictReader(f))
    selection=HERE/"selection.json"
    highlighted=set(json.loads(selection.read_text()).get("plot",[])) if selection.exists() else set()
    data=[r for r in data if r["m"] in ("32","64") and r["challenge"]=="dense"
          and float(r["assumed_weight_return_db"])==1.7 and float(r["photons"])==500000
          and float(r["uses"])==96 and r["material"]=="reference_low_loss_fig2_gvd"
          and float(r["issue_ns"])==6.7]
    fig,axes=plt.subplots(1,2,figsize=(11.5,5.2),sharex=True,sharey=True,layout="constrained")
    colors=Normalize(vmin=15,vmax=35,clip=True)
    for ax,m in zip(axes,("64","32")):
        rows=[r for r in data if r["m"]==m]
        ax.axhline(10,c="#ae7432",ls="--",lw=.9)
        ax.axvline(100,c="#768688",ls=":",lw=.9)
        for code,marker in (("False","o"),("True","^")):
            group=[r for r in rows if r["mirror"]==code]
            pts=ax.scatter([float(r["occupied_dense_mm2"]) for r in group],[float(r["mean_fj"]) for r in group],
                           c=[100*float(r["second_field_rms"]) for r in group],marker=marker,s=33,
                           cmap="viridis",norm=colors,alpha=.83,linewidths=.3,edgecolor="#44545a")
        for r in rows:
            if r["result"] in highlighted:
                ax.scatter(float(r["occupied_dense_mm2"]),float(r["mean_fj"]),s=175,facecolors="none",
                           edgecolors="#be3b25",linewidths=1.8,zorder=5)
        ax.set_title(f"{m} effective rows per step",loc="left",weight="bold",fontsize=13)
        ax.set_xlabel("Optimistic occupied optical area (mm²)")
        ax.grid(alpha=.14)
    axes[0].set_ylabel("Modeled energy (fJ / real MAC)")
    cb=fig.colorbar(pts,ax=axes,shrink=.78,pad=.02,extend="both")
    cb.set_label("Two-stage optical-field RMS error (%)")
    legend=[Line2D([],[],marker=m,ls="",c="#596a72",label=l) for m,l in
            (("o","Compute all teeth"),("^","Generate conjugate partners"))]
    if highlighted:
        legend.append(Line2D([],[],marker="o",ls="",markerfacecolor="none",markeredgecolor="#be3b25",
                             label="Reported operating points"))
    axes[0].legend(handles=legend,frameon=False,loc="upper left",fontsize=9)
    fig.suptitle("Guide reuse at fixed 1,024 × 1,024 matrix size and 313 useful TOPS",weight="bold",fontsize=15)
    plt.savefig(HERE/"energy-area.svg",metadata={"Date":None})


if __name__=="__main__":
    main()
