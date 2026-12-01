"""Plot the observed trained-model penalty and the synthetic attention error budget."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    learned = json.loads((HERE/"learned/next_character.json").read_text())["runs"]
    rows = json.loads((HERE/"state_budget.json").read_text())["rows"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.4, 3.7), layout="constrained")
    styles = [
        ("old_state_", "Both resident fields on every return", "#a43a26", "o"),
        ("dense_mvm_", "All static dense products", "#79428b", "s"),
        ("new_write_", "Each new state increment", "#007673", "^"),
        ("attention_read_", "Attention read only", "#235faa", "D"),
    ]
    for prefix, label, color, marker in styles:
        # Same settings are present for all independently trained models.
        levels = sorted(float(key[len(prefix):]) for key in learned[0]["metrics"]
                        if key.startswith(prefix) and key[len(prefix):].replace(".", "").isdigit()
                        and float(key[len(prefix):]) <= .16)
        xs, ys = [0.], [0.]
        for level in levels:
            key = next(k for k in learned[0]["metrics"] if k.startswith(prefix)
                       and k[len(prefix):].replace(".", "").isdigit() and float(k[len(prefix):]) == level)
            delta = [r["metrics"][key]["all"]["ce_nats"] - r["metrics"]["clean"]["all"]["ce_nats"]
                     for r in learned]
            xs.append(100*level)
            ys.append(100*np.expm1(np.mean(delta)))
        ax.plot(xs, ys, marker=marker, color=color, label=label, markersize=4)
    ax.axhline(5, linewidth=.9, color="0.4", linestyle="dotted")
    for key, label, position in [("only_normalizer_0.15","Normalizer alone",(10.1,46)),
                                 ("only_KV_state_0.15","Matrix alone",(10.6,16.5))]:
        penalty = 100*np.expm1(np.mean([r["metrics"][key]["all"]["ce_nats"] -
                                         r["metrics"]["clean"]["all"]["ce_nats"] for r in learned]))
        ax.scatter(15,penalty,marker="o",facecolors="white",edgecolors="#a43a26",zorder=4)
        ax.annotate(label,(15,penalty),xytext=position,fontsize=8,color="#7a2a1c",
                    arrowprops=dict(arrowstyle="-",color="#7a2a1c",lw=.8))
    ax.set(xlabel="Injected relative field RMS (%)", ylabel="Rise in character perplexity (%)",
           title="Held-out text, 128-character windows", xlim=(-.3,16.6))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for family, label, color in [("four_hot","Sparse keys (4 of 128)","#007673"),
                                  ("elu_plus_one","Dense positive keys (ELU + 1)","#79428b")]:
        ts = sorted({r["tokens"] for r in rows})
        xs, ys, low, high = [], [], [], []
        for t in ts:
            series = sorted((r for r in rows if r["family"]==family and r["source"]=="each_return"
                             and r["tokens"]==t), key=lambda r:r["rms"])
            crossing = next((i for i,r in enumerate(series) if r["median_episode_error"] > .10),None)
            if crossing is None:
                bx.annotate("≥20%",(t,20),xytext=(0,4),textcoords="offset points",ha="center",
                            fontsize=8,color=color)
                bx.scatter(t,20,marker="^",color=color)
                continue
            lo, hi = series[crossing-1], series[crossing]
            cap = np.interp(.10,[lo["median_episode_error"], hi["median_episode_error"]],
                            [lo["rms"],hi["rms"]])*100
            xs.append(t); ys.append(cap)
            low.append(cap-100*lo["rms"]); high.append(100*hi["rms"]-cap)
        bx.errorbar(xs,ys,yerr=[low,high],marker="o",markersize=4,color=color,label=label,capsize=3)
    bx.set(xscale="log",yscale="log",xlabel="Stored tokens (one return per token)",
           ylabel="Allowable noise per return (%)",title="10% RMS budget for attention output",
           ylim=(.35,33))
    bx.set_xticks([16,32,128,512],["16","32","128","512"])
    bx.set_yticks([.5,1,2,5,10,20],["0.5","1","2","5","10","20"])
    bx.xaxis.set_minor_formatter(NullFormatter())
    bx.yaxis.set_minor_formatter(NullFormatter())
    bx.legend(frameon=False, fontsize=8)
    for panel in (ax,bx):
        panel.spines[["top","right"]].set_visible(False)
        panel.grid(axis="y", alpha=.18)
    fig.savefig(HERE/"error-tolerance.svg")


if __name__ == "__main__":
    main()
