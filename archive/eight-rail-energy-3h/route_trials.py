"""Submit matched physical native-route comparisons for the current full-waveform leaders."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import fmean

from native_route import ROUTES, return_loss_budget
from pricing_bridge import reprice_document

BASE = Path(__file__).resolve().parent
ROUTE_INPUTS = ("extra_native_return_db", "extra_signal_return_db", "extra_partial_return_db")


def candidate(folder, row):
    cfg = row["config"]
    if (row["result"]["status"] != "ok" or cfg["challenge"]!="dense" or cfg["brightness"]!=500000 or
            cfg["reads"]!=96 or cfg.get("extra_signal_return_db",0.) or cfg.get("extra_partial_return_db",0.)):
        return None
    rms = row["result"]["rms"]
    if rms[0]>.16 or rms[1]>.24 or min(row["result"]["gain"])<-.1:
        return None
    doc = json.loads((folder/"raw"/(row["id"]+".json")).read_text())
    price = reprice_document(doc)
    return fmean(x["fj_mac"] for x in price["stages"]), row, doc


def select(folder):
    eligible = [p for line in (folder/"trials.jsonl").read_text().splitlines()
                if (p:=candidate(folder,json.loads(line))) is not None]
    installed = [p for p in eligible if p[1]["config"]["return_db"]==3.3]
    favorable = [p for p in eligible if p[1]["config"]["return_db"]<2.]
    return [(label,min(portfolio,key=lambda x:x[0])) for label,portfolio in
            (("installed_3p3db",installed),("lower_loss_packaging",favorable)) if portfolio]


def propose(folder, name):
    emission = []
    for package,(energy,row,doc) in select(folder):
        cfg = dict(row["config"],integrator="gauss",guide_slices=6)
        for key in ("calls","seed","challenge"):
            cfg.pop(key,None)
        s = doc["settings"]
        for label,options in (("lumped_control",None), *ROUTES.items()):
            test = cfg.copy()
            budget = None
            if options is not None:
                budget = return_loss_budget(s["rf_mm"],s["length_mm"],s["ng_signal"],s["ng_partial"],
                        prior_extra_native_db=s.get("extra_native_return_db",0.), **options)
                test.update(budget["replay_overrides"])
            emission.append(dict(parent=row["id"],parent_fj_mac=energy,package=package,route=label,
                                 scope="Trainable forward read including the extra partial frame selector.",
                                 native_route_budget=budget,config=test,calls=4,seed=743119,challenge="dense"))
    out = folder/"proposals"/(name+".json")
    if out.exists():
        raise FileExistsError(out)
    temp=out.with_suffix(".part")
    temp.write_text(json.dumps(dict(proposed_at_utc=datetime.now(timezone.utc).isoformat(),
            rationale="Apply the actual routed native length, positive mode and dichroic excess, fast MZI and partial frame selector to each package-specific leader. Add two material crossings only for the heterogeneous spiral. Compare the same matrices, pump and RF hardware across arms under Gauss-6 propagation. Full native route replaces the original combined lap loss before adding the distinct existing GDD compensation excess.",candidates=emission),indent=1)+"\n")
    temp.replace(out)
    print(folder.name,len(emission),[(e["package"],e["parent"]) for e in emission if e["route"]=="lumped_control"])
    return out


def fourth_port(folder, prior, name):
    """Change only the passive partial return, keeping parent samples exactly matched."""
    entries = []
    for row in json.loads(prior.read_text())["candidates"]:
        route=row["route"]
        if route not in ROUTES:
            continue
        raw=json.loads((folder/"raw"/(row["parent"]+".json")).read_text())
        c=raw["settings"]
        budget=return_loss_budget(c["rf_mm"],c["length_mm"],c["ng_signal"],c["ng_partial"],
                                  prior_extra_native_db=c.get("extra_native_return_db",0.),
                                  **dict(ROUTES[route],frame_selector_mm=0.,frame_selector_total_db=0.))
        entries.append(dict(row, route=route+"_fourth_port",matched_to=prior.name,
                            native_route_budget=budget, config={**row["config"],**budget["replay_overrides"]}))
    dest=folder/"proposals"/(name+".json")
    if dest.exists():
        raise FileExistsError(dest)
    tmp=dest.with_suffix(".part")
    tmp.write_text(json.dumps(dict(proposed_at_utc=datetime.now(timezone.utc).isoformat(),
           rationale="Use the unused input of the existing 2x2 release MZI to supply the error in write slots. Its timed cross state simultaneously sends converter residual to the row while injecting fresh g into the circulating path. Remove one frame selector per guide, lengthen the passive partial return by 4 mm, price both changes and compare exactly the original forward matrices, sources and waveforms. Write timing, dispersion, row isolation, RF hold and finite extinction still need independent validation.",candidates=entries),indent=1)+"\n")
    tmp.replace(dest)
    print(folder.name,len(entries),name)


def table(folder, paths, out):
    # Match the numeric configuration and the seed/call integrator exactly.
    def canonical(d):
        return json.dumps(d, sort_keys=True, separators=(",",":"))
    trials = {canonical(r["config"]):r for line in (folder/"trials.jsonl").read_text().splitlines()
              if (r:=json.loads(line))}
    w = csv.writer(out)
    w.writerow(("proposal","package","parent","route","trial","seed","calls","challenge","status","signal_lap_db","partial_lap_db",
                "fj_mac","field_rms_stage1","field_rms_stage2","min_gain_stage1_db","min_gain_stage2_db",
                "max_incident_matrix_peak_w","max_input_opa_cold_w","max_row_opa_cold_w","rejection"))
    for path in paths:
        for entry in json.loads(path.read_text())["candidates"]:
            c={**entry["config"],**{k:entry[k] for k in ("seed","calls","challenge")}}
            row=trials.get(canonical(c))
            if not row:
                continue
            base=.15+(c["rf_mm"]-1.9)*.15/10+c.get("extra_native_return_db",0.)
            a=base+c.get("extra_signal_return_db",0.)
            b=base+c.get("extra_partial_return_db",0.)
            status=row["result"]["status"]
            if c.get("native_route_scenario"):
                raw=json.loads((folder/"raw"/(row["id"]+".json")).read_text())
                routed=raw.get("native_route_budget") or entry.get("native_route_budget")
                if routed:
                    a,b=[routed["configured_native_return_db_excluding_guide"][k] for k in ("signal","partial")]
            val=[None]*8
            if status=="ok":
                price=reprice_document(json.loads((folder/"raw"/(row["id"]+".json")).read_text()))
                meters=[s["raw_meter"] for s in price["stages"]]
                peaks=[max(m.get("max_guide_pump_w_by_vector") or [0.]) for m in meters]
                val=[fmean(s["fj_mac"] for s in price["stages"]),*row["result"]["rms"],*row["result"]["gain"],
                     max(peaks) or None, max((m.get("input_cold_peak_pump_w",0.) for m in meters),default=None),
                     max((m.get("row_cold_peak_pump_w",0.) for m in meters),default=None)]
            w.writerow((path.name,entry["package"],entry["parent"],entry["route"],row["id"],c["seed"],c["calls"],c["challenge"],status,a,b,*val,row["result"].get("reason","")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--propose")
    parser.add_argument("--table",type=Path)
    parser.add_argument("--fourth-port",type=Path, help="Previous full native-route proposal to match.")
    parser.add_argument("--name",help="New fourth-port proposal name.")
    args=parser.parse_args()
    if args.propose:
        propose(args.run,args.propose)
    if args.fourth_port:
        if not args.name:
            parser.error("--fourth-port needs --name")
        fourth_port(args.run,args.fourth_port,args.name)
    if args.table:
        tmp=args.table.with_name(f".{args.table.name}.{os.getpid()}.tmp")
        with tmp.open("w",newline="") as stream:
            table(args.run,sorted((args.run/"proposals").glob("*-native-route*.json")),stream)
        tmp.replace(args.table)
