"""Pool identical devices across search streams and compare independent waveform replays."""
import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean

from campaign import FINAL_SEEDS, METADATA, metrics
from pricing_bridge import reprice_document
from replay import Settings


SEARCHES = ("run", "dispersion-run", "routed-original", "routed-fourth-port")


def populations(base, *, blind_only=False):
    """A row in a group has identical optics, input power, source pricing and challenge.

    For a repeated seed keep the highest-fidelity/longest trace. Numerical grids
    only merge across seeds after repricing at the stored source reference plane.
    """
    groups = defaultdict(dict)
    defaults = asdict(Settings())
    for search in SEARCHES:
        root = base/search
        for line in (root/"trials.jsonl").read_text().splitlines():
            row = json.loads(line)
            cfg = row["config"]
            if row["result"]["status"] != "ok":
                continue
            if blind_only and (row["phase"] != "final" or cfg["seed"] not in FINAL_SEEDS):
                continue
            path = root/"raw"/(row["id"]+".json")
            raw = reprice_document(json.loads(path.read_text()))
            if not raw["rf_driver"]["release_rf_eligible"]:
                continue
            physical = {k:v for k,v in (defaults | raw["settings"]).items() if k not in METADATA}
            price = raw["stages"][0]["ledger"]["pricing"]
            # Expanded settings make an implicit 1.5 dB source price equivalent
            # to the same explicit price. Preserve named and lumped geometries.
            key = (tuple(sorted(physical.items())),tuple(sorted(price.items())),cfg["challenge"])
            seed = cfg["seed"]
            fidelity = (cfg.get("integrator")=="gauss",cfg.get("guide_slices",3),cfg["calls"])
            prev = groups[key].get(seed)
            if prev is None or fidelity > prev[0]:
                groups[key][seed] = (fidelity,path,raw)
    return groups


def summarize(groups, base):
    for unique in groups.values():
        runs = list(unique.values())
        _,_,example = runs[0]
        cfg = example["settings"]
        data = [metrics(x[2]) for x in runs]
        paths = [str(x[1].relative_to(base)) for x in runs]
        yield dict(
            card=cfg["material_card"], guide_mm=cfg["length_mm"],
            grating_sweep_rad_mm=cfg.get("qpm_end_to_end_sweep_rad_mm",0.),
            native_route=cfg.get("native_route_scenario") or "lumped_or_fixed_loss",
            fourth_port=cfg.get("error_through_release",False),
            native_extra_db=cfg.get("extra_native_return_db",0.),
            gdd_compensation=cfg.get("native_gdd_compensation",0.),
            return_db=cfg["return_db"],rf_mm=cfg["rf_mm"],rf_group=cfg["rf_group"],
            brightness=cfg["brightness"], challenge=cfg["challenge"], seeds=len(unique),
            vectors=sum(q[2]["settings"]["calls"] for q in runs),
            energy_mean_fj=fmean(d["energy"] for d in data),
            energy_min_fj=min(d["energy"] for d in data),energy_max_fj=max(d["energy"] for d in data),
            worst_stage1_rms=max(d["rms"][0] for d in data),
            worst_stage2_rms=max(d["rms"][1] for d in data),
            lowest_local_gain_db=min(min(d["gain"]) for d in data),
            source_delivery_db=example["stages"][0]["ledger"]["pricing"]["pump_delivery_db"],
            max_matrix_guide_peak_w=max((s["raw_meter"].get("programmed_matrix_cold_peak_pump_w",0.)
                                        for _,_,r in runs for s in r["stages"]),default=0.) or None,
            paths=" ".join(paths))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--blind-only",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    rows=sorted(summarize(populations(args.root,blind_only=args.blind_only),args.root),
                key=lambda r:r["energy_mean_fj"])
    if not rows:
        raise SystemExit("No qualifying traces in the requested search phase.")
    with args.out.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
