"""Timed, resumable full-waveform search for the 1024-square, eight-rail design."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys
import time

from length_screen import length_centers

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TRAIN_SEED = 493721
VALIDATION_SEEDS = (625011, 790913)
FINAL_SEEDS = (938187, 179561, 505231)
METADATA = {"calls", "seed", "challenge", "guide_slices", "integrator"}
BASE = dict(length_mm=.75, input_db=9, input_mm=.85, row_db=43, row_mm=4.5,
            rf_mm=4.5, rf_group=2, brightness=500000, mask_db=1.15, reads=96,
            return_db=3.30, amplifier_return_db=3.30, feedback=.70)
LIMITS = dict(input_db=(0, 14), input_mm=(.65, 5.0), row_db=(32, 49), row_mm=(3.5, 8),
              rf_mm=(2.75, 7), length_mm=(.02, 3.5), mask_db=(-.2, 3.0), feedback=(.50, .94),
              amplifier_feedback=(.45,.90))
GRID = dict(input_db=(0, 3, 6, 8, 9, 10, 11, 12, 14), input_mm=(.85, 1.3, 2, 3, 4),
            row_db=(36, 39, 41, 43, 45, 47), row_mm=(4, 4.5, 5, 5.5, 6.5),
            rf_mm=(3, 3.5, 4, 4.5, 5, 5.5, 6), mask_db=(.40, .8, 1.15, 1.45, 1.75, 2),
            amplifier_feedback=(.50,.566,.63,.67,.73,.80,.85))


def prior_controls():
    candidates=[]
    for card,length,gdd,extra,chirp in (
        ("narrow_ridge_model",1.,.85,.01,0.),
        ("narrow_ridge_moderate_loss",.85,.85,.02,0.),
        ("narrow_ridge_derated",.85,.85,.02,0.),
        ("reference_low_loss_fig2_gvd",.70,0.,0.,0.),
        ("reference_low_loss_fig2_gvd",1.70,0.,0.,16.)
    ):
        for release in (False,True):
            cfg=dict(material_card=card,length_mm=length,native_gdd_compensation=gdd,
                     extra_native_return_db=extra,input_db=9.5,input_mm=.9,rf_mm=3.,
                     mask_db=1.65,error_through_release=release,integrator="gauss",
                     guide_slices=12 if chirp else 6)
            if chirp:
                cfg["qpm_end_to_end_sweep_rad_mm"]=chirp
            candidates.append(dict(config=cfg))
    return dict(rationale="Replay the earlier uniform, chirped and derated type-II device hypotheses "
                "at fixed brightness and packaged return loss. Keep the additional-selector and "
                "fourth-port layouts as physically costed alternatives.",candidates=candidates)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def signature(config, physical=False):
    return json.dumps({k:v for k,v in config.items() if not physical or k not in METADATA},
                      sort_keys=True, separators=(",", ":"))


def append(path, data):
    with path.open("a") as stream:
        stream.write(json.dumps(data, allow_nan=False) + "\n")


def metrics(raw):
    if raw.get("status") == "rejected" or raw.get("rejected"):
        return {"status":"rejected", "reason":raw.get("rejected") or raw.get("reason")}
    from pricing_bridge import reprice_document
    priced = reprice_document(raw)
    if not priced["rf_driver"]["release_rf_eligible"]:
        return dict(status="rejected", reason="Partial-release switch misses its isolation or guard-time budget.")
    stages = priced["stages"]
    if len(stages) != 2:
        raise ValueError("incomplete two-stage optical replay")
    costs = [s["ledger"]["total_fj_mac"] for s in stages]
    return dict(status="ok", energy=mean(costs), stage_energy=costs,
                pump_boundary=stages[0]["ledger"]["pump_boundary"],
                ingress_db=stages[0]["ledger"]["pricing"]["pump_delivery_db"],
                rms=[s["whole_record_rms"] for s in stages],
                gain=[s["min_local_gain_db"] for s in stages])


def loss(row, band="main"):
    # Penalties guide proposals. Recorded energy/error/gain always remain separate.
    r = row["result"]
    e1,e2 = r["rms"]
    limit1,limit2 = (.16,.24) if band == "main" else (.13,.20)
    return (math.log(max(r["energy"],1e-9)) + 12 * max(0, e1 - limit1) +
            10 * max(0, e2 - limit2) + 1.2 * max(0, -.10 - min(r["gain"])))


class Proposer:
    def __init__(self, folder, cards, centers, seed=44603, route=None, fourth_port=False, pump_boundary="on_chip"):
        self.folder, self.cards, self.centers = folder, list(cards), centers
        self.cards_data = cards
        self.sequence = 0
        self.history = []
        self.seen = set()
        self.frozen = None
        self.seed = seed
        self.route = route
        self.fourth_port = fourth_port
        self.pump_boundary = pump_boundary

    def record(self, row):
        self.history.append(row)
        self.seen.add(signature(row["config"]))

    def train(self, card=None):
        return [r for r in self.history if r["result"]["status"]=="ok"
                and r["phase"] in ("control","explore","adaptive","semantic","validation")
                and r["config"]["challenge"]=="dense"
                and (card is None or r["config"]["material_card"]==card)]

    def shortlist(self, card, limit=5):
        rows = self.train(card)
        unique = {}
        for row in rows:
            unique.setdefault(signature(row["config"],True), []).append(row)
        if not unique:
            return []
        chosen = []
        for mode, fixed_brightness in (("main",True), ("tight",True), ("main",False)):
            keys = [k for k,v in unique.items() if not fixed_brightness or v[0]["config"]["brightness"] == 500000]
            ordered = sorted(keys, key=lambda key: max(loss(r,mode) for r in unique[key]))
            for key in ordered[:limit]:
                if key not in chosen:
                    chosen.append(key)
        return [dict(unique[key][0]["config"]) for key in chosen]

    def propose(self, fraction):
        self.sequence += 1
        rng = random.Random(self.seed + 1277*self.sequence)
        def request(config, phase, calls=3, seed=TRAIN_SEED, challenge="dense"):
            c = {**BASE, **config, "calls":calls, "seed":seed, "challenge":challenge}
            if self.pump_boundary is not None:
                c["pump_boundary"]=self.pump_boundary
                if self.pump_boundary=="on_chip" and "pricing" in c:
                    # Historic proposals may carry upstream source assumptions. Only
                    # their on-chip electrical loads can differentiate this search.
                    from ledger import Pricing
                    prices=Pricing.for_config(c)
                    c["pricing"]={key:value for key,value in c["pricing"].items()
                                  if getattr(prices,key)!=getattr(Pricing(),key)}
                    if not c["pricing"]:
                        del c["pricing"]
            if self.route:
                c["native_route_scenario"]=self.route
                if self.fourth_port is not None:
                    c["error_through_release"]=self.fourth_port
                elif "error_through_release" not in c:
                    c["error_through_release"]=phase=="explore" and self.sequence%2==0
            if phase == "final":
                c.update(integrator="gauss",guide_slices=max(6,c.get("guide_slices",3),
                         12 if c.get("qpm_end_to_end_sweep_rad_mm") else 0))
            if signature(c) not in self.seen:
                return phase,c

        if fraction >= .77 and self.frozen is None:
            dest = self.folder/"frozen.json"
            if dest.exists():
                self.frozen = read(dest)
            else:
                self.frozen = {card:self.shortlist(card,3) for card in self.cards}
                save(dest, self.frozen)
        if self.frozen is not None:
            # Round-robin by rank, challenges and card, then by independent seed.
            for rank in range(6):
                for seed in FINAL_SEEDS:
                    for challenge,calls in (("dense",8),("focus",3)):
                        for card in sorted(self.cards, key=lambda name: (name.startswith(("ti_diffused","kumar_")),name)):
                            members = self.frozen.get(card,[])
                            if rank < len(members):
                                if p := request(members[rank],"final",calls,seed,challenge):
                                    return p

        # Human/agent proposals enter through the same cost and feasibility checks.
        inbox = self.folder/"proposals"
        for path in sorted(inbox.glob("*.json")):
            for candidate in read(path)["candidates"]:
                cfg = candidate["config"]
                if cfg["material_card"] not in self.cards:
                    continue
                if p := request(cfg,"semantic",candidate.get("calls",3),
                                candidate.get("seed",TRAIN_SEED),candidate.get("challenge","dense")):
                    return p
        controls = [(1.,9,.85,43,4.5,4.5,500000,1.15),
                    (1.,0,.85,45,5.,3.,360000,.36),
                    (.8,9,1.75,43,4.5,4.5,500000,1.15),
                    (1.15,9,.85,43,4.5,4.5,500000,1.15)]
        for ratio,inp,inpmm,row,rowmm,rf,bright,trim in controls:
            for card in self.cards:
                center = self.centers[card]
                if p := request(dict(material_card=card,length_mm=round(center*ratio,3),
                              input_db=inp,input_mm=inpmm,row_db=row,row_mm=rowmm,rf_mm=rf,
                              brightness=bright,mask_db=trim),"control"):
                    return p

        for attempt in range(1000):
            card = rng.choice(self.cards)
            if fraction>.12 and self.sequence%8 in (0,1):
                for cfg in self.shortlist(card,3):
                    seed = rng.choice(VALIDATION_SEEDS)
                    if p := request(cfg,"validation",5,seed):
                        return p
            parents = self.shortlist(card,5)
            if parents and rng.random()<.70:
                c = {**rng.choice(parents)}
                for k in rng.sample(list(GRID)+["length_mm","feedback"],rng.randint(1,3)):
                    if k=="length_mm":
                        value = c[k]*math.exp(rng.uniform(-.32,.32))
                    elif k=="feedback":
                        value = rng.choice((.58,.63,.66,.68,.70,.72,.75,.80))
                    else:
                        value = rng.choice(GRID[k])
                    lo,hi=LIMITS[k]
                    c[k] = round(min(max(value,lo),hi),3)
                phase="adaptive"
            else:
                c = {k:rng.choice(v) for k,v in GRID.items()}
                c["length_mm"] = round(max(.02,min(3.5,self.centers[card] *
                                       math.exp(rng.uniform(-.60,.36)))),3)
                c["brightness"] = rng.choice((500000,500000,500000,360000,650000))
                c["material_card"] = card
                phase="explore"
            if p := request(c,phase):
                return p
        raise RuntimeError("Unable to propose a unique trial")


def run(args):
    out = args.output.resolve()
    for name in ("configs","raw","logs","proposals"):
        (out/name).mkdir(parents=True, exist_ok=True)
    lock = (out/"campaign.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cards = read(HERE/"materials/cards.json")
    if "cards" in cards:
        cards=cards["cards"]
    cards = {k:v for k,v in cards.items() if v["category"] != "unverified_dispersion_design_target"}
    if args.materials:
        missing = set(args.materials) - cards.keys()
        if missing:
            raise ValueError(f"Unknown or ineligible material cards: {sorted(missing)}")
        cards = {key:cards[key] for key in args.materials}
    centers=length_centers(cards,out/"length-screen.csv")
    state_path=out/"campaign.json"
    if state_path.exists():
        state=read(state_path)
        state["length_centers"] = centers
        save(out/"material-cards.json", cards)
        if state["status"]=="complete":
            return
    else:
        start=time.time()
        state=dict(start_epoch=start, start_utc=utc(), deadline_epoch=start+args.seconds,
                   requested_seconds=args.seconds, workers=args.workers, status="running",
                   self_accounting="elapsed from first corrected search launch", length_centers=centers,
                   proposal_seed=args.seed,pump_boundary=args.pump_boundary or "on_chip")
        save(out/"material-cards.json", cards)
        save(state_path,state)
        if args.prior_controls:
            save(out/"proposals/000-prior-controls.json",prior_controls())
    if "native_route" not in state:
        # Resume evidence captured before geometry-aware routing without changing its boundary.
        historic = (out/"trials.jsonl").exists()
        route = None if historic else args.native_route
        state.update(native_route=None if route=="lumped_control" else route,
                     error_through_release=False if historic else (
                         None if args.compare_error_ports else args.fourth_port))
        save(state_path,state)
    # A resumable directory created before pump boundaries were named was
    # priced as electrical. Its children keep the original source convention.
    boundary=state.get("pump_boundary","electrical")
    if args.pump_boundary is not None and args.pump_boundary!=boundary:
        raise ValueError("Use a new output directory to change a running campaign's pump boundary.")
    p=Proposer(out,cards,centers,state["proposal_seed"],state["native_route"],
               state["error_through_release"],state.get("pump_boundary"))
    trials_file=out/"trials.jsonl"
    if trials_file.exists():
        for line in trials_file.read_text().splitlines():
            r=json.loads(line)
            if r["result"]["status"]=="ok":
                r["result"]=metrics(read(out/"raw"/(r["id"]+".json")))
            p.record(r)
    initial=set(r["id"] for r in p.history)
    # Completed durable output can survive a controller restart before journal append.
    retry=[]
    for path in sorted((out/"configs").glob("*.json")):
        n=path.stem
        if n not in initial:
            config=read(path)
            if (out/"raw"/(n+".json")).exists():
                r=metrics(read(out/"raw"/(n+".json")))
                row=dict(id=n,config=config,phase=n.split("-")[1],result=r,finished=utc(),recovered=True)
                append(trials_file,row);p.record(row)
            else:
                retry.append((n,n.split("-")[1],config))
    p.sequence=len(p.history)+len(retry)
    number=len(list((out/"configs").glob("*.json")))
    live={}
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             NUMEXPR_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    next_update=0
    while time.time()<state["deadline_epoch"] or live:
        for n, (proc,log,c,phase,began) in list(live.items()):
            if time.monotonic()-began>900:
                proc.kill()
            if proc.poll() is None:
                continue
            log.close()
            raw_path=out/"raw"/(n+".json")
            try:
                if proc.returncode!=0:
                    raise ValueError(f"replay exit {proc.returncode}")
                result=metrics(read(raw_path))
            except (OSError,KeyError,TypeError,ValueError) as error:
                result=dict(status="error",reason=str(error))
            row=dict(id=n,config=c,phase=phase,result=result,finished=utc(),
                     seconds=round(time.monotonic()-began,2))
            append(trials_file,row);p.record(row);del live[n]
        if len(p.history)>=12 and all(r["result"]["status"]=="error" for r in p.history[-12:]):
            raise RuntimeError("12 consecutive infrastructure errors, inspect replay logs before resuming")
        now=time.time()
        fraction=(now-state["start_epoch"])/state["requested_seconds"]
        while now<state["deadline_epoch"] and len(live)<args.workers:
            if retry:
                n,phase,c=retry.pop(0)
            else:
                phase,c=p.propose(fraction)
                number+=1
                n=f"{number:05}-{phase}"
                save(out/"configs"/(n+".json"),c)
            p.seen.add(signature(c))
            log=(out/"logs"/(n+".log")).open("w")
            proc=subprocess.Popen([sys.executable,"-B",str(HERE/"replay.py"),"--pump-boundary",boundary,"--config",
                            str(out/"configs"/(n+".json")),"--out",str(out/"raw"/(n+".json"))],
                            cwd=REPO,stdout=log,stderr=subprocess.STDOUT,env=env)
            live[n]=(proc,log,c,phase,time.monotonic())
        if now>=next_update or not live:
            state.update(last_update=utc(),elapsed_seconds=round(now-state["start_epoch"],1),
                         completed=len(p.history),statuses=dict(Counter(r["result"]["status"] for r in p.history)),
                         phases=dict(Counter(r["phase"] for r in p.history)),in_flight=list(live))
            save(state_path,state)
            next_update=now+10
        if live:
            time.sleep(2)
    from reprice import write_scores
    if trials_file.exists():
        write_scores(out,out/"scores.csv")
    state.update(status="complete",finished_utc=utc())
    save(state_path,state)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--seconds",type=float,default=10800)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--seed",type=int,default=44603)
    parser.add_argument("--materials",nargs="+",help="restrict the search to named evidence cards")
    parser.add_argument("--pump-boundary",choices=("on_chip","electrical"),
                        help="price supplied pump light on chip (default for new searches) or its source electricity")
    parser.add_argument("--native-route",default="monolithic_place_spiral",
                        help="component-priced native route; use lumped_control to reproduce the historical assumption")
    ports=parser.add_mutually_exclusive_group()
    ports.add_argument("--fourth-port",action="store_true",
                       help="admit the write error through the spare port of the release switch")
    ports.add_argument("--compare-error-ports",action="store_true",
                       help="compare dedicated frame selectors and a shared release switch")
    parser.add_argument("--prior-controls",action="store_true",
                        help="include the archived narrow, derated and chirped starting points")
    args=parser.parse_args()
    if args.seconds<=0 or args.workers<1:
        parser.error("Use a positive duration and worker count.")
    run(args)
