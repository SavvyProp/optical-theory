"""Plot the frozen sourced-device front at equal assumed bias per native amplifier."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    doc = json.loads((HERE / "shortlist.json").read_text())
    rows = {v["id"]: v for v in doc["shortlist"]}
    series = [
        ("guard52.5", "8-rail temporal, two lanes", "#087F8C", "-"),
        ("restored-fold128-offline", "4-rail folded, scalar core", "#4842A1", "-"),
        ("material-loaded", "4-rail folded, material core", "#BB602A", "--"),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "savefig.transparent": False})
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    fig.subplots_adjust(left=.095, right=.97, top=.83, bottom=.27)
    xx = np.linspace(0, 15, 151)
    for key, label, color, line in series:
        if key not in rows:
            continue
        r = rows[key]
        b = r["component_and_write_budget"]
        start = b["worst_core_fJ_MAC"] + b["gate_fJ_MAC_at_half_volt"]
        slope = 2 * r["native_optical_amplifiers"] / r["sustained_real_TOPS_per_device"]
        ax.plot(xx, start + slope * xx, line, color=color, linewidth=2.4,
                label=f"{label}   ·   {r['sustained_real_TOPS_per_device']:.1f} TOPS")
    ax.axhline(10, linestyle=(0, (2, 3)), linewidth=1, color="#53616b")
    ax.text(14.8, 10.4, "10 fJ target", ha="right", va="bottom", color="#53616b", fontsize=8)
    ax.set(xlim=(0, 15), ylim=(0, 34), xlabel="Assumed static power per native SOA (mW)",
           ylabel="Modeled energy (fJ per useful real MAC)")
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.grid(axis="y", alpha=.2, linewidth=.8)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.text(.095, .94, "Static amplifier power changes the preferred 128 × 128 layout",
             fontsize=15, fontweight="bold", va="top")
    fig.text(.095, .875, "96 independent inputs per matrix  ·  matched optical weights  ·  occupied on-chip devices",
             fontsize=9, color="#47545e")
    fig.text(.095, .14, "Lines add the declared 0.5 V gate scenario and SOA bias to the largest held-out two-layer core cost.",
             fontsize=8.5)
    fig.text(.095, .095, "The folded material case uses one W-specific modeled nonlinear fit. The other two use offline linear compilation.",
             fontsize=8.5)
    fig.text(.095, .05, "External source electronics, package loads and the laser for a newly generated input remain additional.",
             fontsize=8.5)
    fig.savefig(HERE / "bias-energy.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
