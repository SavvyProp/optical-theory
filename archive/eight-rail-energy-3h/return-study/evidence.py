"""Render the dated energy, precision, gain and layout evidence from sealed physical records."""
from datetime import datetime,timezone
import json
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from area import area_for_record
from pricing_bridge import reprice_document

SINGLE="single-parity/"
tables={
"One vector per issue":[
    ("128 guides, nominal routed screen","../routed-fourth-port/raw/00025-semantic.json"),
    ("64 guides, even fanout of eight, matched gains","single-parity/routed-equal.json"),
    ("64 guides, balanced four-way fanout, holdout 1",SINGLE+"balanced-A-held1.json"),
    ("Same balanced array, holdout 2",SINGLE+"balanced-A-held2.json"),
    ("Balanced, row gain lower by 1.25 dB, holdout 1",SINGLE+"qualified-quiet-held-zero.json"),
    ("Same lower row gain, holdout 2",SINGLE+"qualified-quiet-held-zero2.json"),
    ("Balanced, row gain lower by 2.55 dB, holdout 1",SINGLE+"strict-held1.json"),
    ("Same lower row gain, holdout 2",SINGLE+"strict-held2.json"),
],
"Two independent vectors per issue, same matrix":[
    ("2 × 128 guides, independent returns","dual-routed-control.json"),
    ("2 × 128, serial weight","dual-routed-shared.json"),
    ("2 × 128, serial weight, independent holdout","dual-routed-heldout.json"),
    ("2 × 128, independent, favorable package","dual-routed-premium-control.json"),
    ("2 × 128, serial, favorable package","dual-routed-premium-shared.json"),
    ("2 × 64 balanced guides, independent returns",SINGLE+"paired-control.json"),
    ("2 × 64 balanced, serial weight",SINGLE+"paired-shared.json"),
    ("2 × 64 serial, jointly programmed and calibrated",SINGLE+"paired-joint.json"),
],
"Known storage dispersion and concentrated signals":[
    ("64 balanced, −10/−10 ps²/km",SINGLE+"qualified-quiet-held-neg10.json"),
    ("Same negative dispersion, second holdout",SINGLE+"qualified-quiet-held-neg10b.json"),
    ("64 balanced, +50/+50 ps²/km",SINGLE+"qualified-quiet-held-plus50.json"),
    ("64 balanced, nominal gain, focused reflection",SINGLE+"balanced-A-focus.json"),
    ("64 balanced, lower row gain, focused reflection",SINGLE+"qualified-quiet-focus-zero.json"),
    ("64 balanced, stiffer OPAs and +8 dB row, focused reflection",SINGLE+"focused-capacity.json"),
    ("2 × 128, 1.05 mm, independent focused outputs","dual-00066-independent-focus.json"),
]}


def run():
    stamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    text=["# Eight-rail pump-reuse and single-parity results","",f"Evidence updated {stamp}.","",
          "Each result counts 1,048,576 real MACs per independently completed vector. RMS is the normalized full-record optical field error after one stage and after two cascaded stages. Gain is the weakest observed local coherent gain, including both lanes when present. Energy is the mean wall-supply cost per stage. The native eight-rail, 500,000-photon-per-unit ports are preserved.",
          "",
          "The main comparison uses the 1.00 mm narrow-ridge material projection, 3 mm native RF electrodes, the fourth-port PLACE-spiral route, 10% pump sources, 1.5 dB fresh ingress and 3.3 dB external return. The favorable package sensitivity assumes 0.7 dB ingress and 1.7 dB return for both matrix and amplifier pumps. Footprints are optimistic occupied photonic areas with external fiber storage. The normalized type-II conversion and package are modeled combinations. [Physical material assumptions](../materials/README.md) · [Electrical boundary](../accounting.md) · [Layout assumptions](../native-layout.md)",""]
    for title,items in tables.items():
        text.extend([f"## {title}","","| Physical case | Probes | fJ/MAC | RMS 1 / 2 | Weakest gain | Useful TOPS | Packed mm² | TOPS/mm² |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for name,filename in items:
            path=HERE/filename
            if not path.exists():
                continue
            r=reprice_document(json.loads(path.read_text()))
            if r.get("status")!="ok":
                continue
            s1,s2=r["stages"]
            probes=(2*r["probe_pairs_per_stage"] if "pair" in r else r["settings"]["calls"])
            energy=mean(s["fj_mac"] for s in (s1,s2))
            gain=min(s["min_local_gain_db"] for s in (s1,s2))
            area=area_for_record(r)["cases"]["packed"]["occupied_mm2"]
            rate=f'{r["rate_TOPS"]:.2f}'
            density=f'{r["rate_TOPS"]/area:.3f}'
            if "matrix_calibration" in r:
                density+=f' peak / {r["matrix_calibration"]["sustained_rate_TOPS"]/area:.3f} sustained'
                rate+=f' peak / {r["matrix_calibration"]["sustained_rate_TOPS"]:.2f} sustained'
            text.append(f'| [{name}]({filename}) | {probes} | {energy:.2f} | {100*s1["whole_record_rms"]:.2f}% / {100*s2["whole_record_rms"]:.2f}% | {gain:+.3f} dB | {rate} | {area:,.2f} | {density} |')
        text.append("")
    text.extend(["Each paired result uses 96 total same-matrix vectors, split into 48 two-vector issues. The next stage loads a distinct matrix and receives the full noisy optical output on each lane. Cold plus measured hot refills estimate the 96-vector resident horizon. The probe count is the number of optical vectors actually propagated per stage. A single vector with a unique matrix cannot claim the pair's energy or throughput.",
        "",
        "The standard series link allows 0.75 dB 770 nm insertion including a middle native dump, 25 dB native rejection at each of three selectors, 0.001 ps² residual spectral curvature, 5 fs timing jitter and 0.02 rad carrier jitter. Active high-band registration is budgeted at 1 mW per link. The two-array 64-guide control and series reader were each set to their own calculated passive-optimal feedback before the evaluated matrices were drawn. [Handoff and residual-field model](two_lanes.py) · [Passive native leakage](wdm_link.py) · [64-guide derivation and calibration](single-parity/README.md)",
        "",
        "The bounded single-parity inverse attenuates unimportant exterior rows using the physical row-filter response. Native output and out-of-band fields continue through the nonlinear simulation. A root-mean-square score on dense inputs describes that ensemble. The concentrated tests show the shorter dynamic range of the current amplifiers and the matrix-dependent peak pump requirement. The physical readout model covers forward reads. The native SFG gradient and rank-one update have ideal basis checks, while training-write injection, noise and storage fidelity require a physical write replay.",
        "",
        "The favorable-package 2 × 128 series case spends 65.11 fJ/MAC on weight generation, 17.27 on the input amplifier, 12.46 on the row amplifier, 27.25 on RF and 0.41 on static trims. Increasing source efficiency to 25% gives 65.60 fJ/MAC. Continuously reusing the same matrix at 10% gives 118.35 fJ/MAC. Even granting unit source and RF efficiency and lossless fresh delivery gives 26.20 fJ/MAC on the same optical waveforms. [Physical trace](dual-routed-premium-shared.json) · [Repricing scenarios](../sensitivity.py)",
        ""])
    if (HERE/SINGLE/"paired-joint.json").exists():
        text.extend(["The jointly programmed 2 × 64 pair retains a single weight bank for both chips. It pays for a 0.85 dB interlane route, 64 trims at 5 mW per site during the issued burst and a 1 μs calibration per matrix at the same trim power. The additional 320 nJ per matrix and the interruption of the 321.6 ns issue burst are included. This uses a modeled acquisition time and calibratable transfer, with a separate output-port native dump. [Calibration and transfer assumptions](single-parity/paired-joint.link.json)", ""])
    text.append("[Complete sampled comparison and component powers](comparison.csv) · [Reproduction CLI](README.md)")
    (HERE/"RESULTS.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    run()
