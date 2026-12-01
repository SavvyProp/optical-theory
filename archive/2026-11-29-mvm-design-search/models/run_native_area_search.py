"""Run area-conditioned two-stage Fourier MVM propagation until a shared deadline.

Fixed-branch designs share all broadband components. Each selected point has
a full nominal site and delay inventory, explicit clearing slots, charged
optical pump energy, finite time registers and an independently weighted
optical successor. The search includes resident masks and direct delivery.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import time
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from multiplier_area import DEFAULT_AREA_BUDGETS_MM2, FOURIER, density_objectives, fixed_area_metrics, fourier_area
from optimize_mvm import save_json, scalar
from loaded_tradeoffs import capacity_nominees, review_front, widest_geometry_pools


@dataclass(frozen=True)
class Design:
    width: int
    branches: int
    issue_ps: int
    dfg_visits: int
    resident: bool
    gain_db: float = 28.
    photons: int = 200000
    slope: float = 4.
    margin_db: float = .22
    weight_loss_db: float = .1
    tap: float = .25


def clock():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_probe(design, seed, calls, kind, probe_profile=None):
    # This import tree is shared with the audited 64x64 two-branch experiment.
    sys.path.insert(0, str(FOURIER))
    from fourier64_register import field_windows
    from tapped_weight_bank import TappedWeightStage, case

    at = time.time()
    ledger = fourier_area(design.width, design.branches, design.issue_ps,
                          design.dfg_visits, design.resident, include_ledger=True)
    settings = asdict(design)
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    timing = ledger.pop("area_timing")
    ledger.pop("floorplan")
    per_branch = design.width // design.branches
    ends = range(per_branch-1, design.width, per_branch)
    windows = field_windows(1.5, .03, 40., samples=20*design.width, width=design.width, ends=ends)

    def stage(*args, **kwargs):
        return TappedWeightStage(*args, **kwargs, vector_period_ps=design.issue_ps,
                                 dfg_pump_histories=timing["dfg_pump_histories"],
                                 weight_tap=design.tap if design.resident else 1.,
                                 weight_reseed=32 if design.resident else 1,
                                 weight_storage_db=design.weight_loss_db,
                                 pump_return_loss_db=.8, branch_window_transmission=windows)

    fresh = kind == "fresh_matrix_panel"
    r = case(design.width, design.branches, 1, design.dfg_visits, design.gain_db,
             design.photons, design.slope, .756, .03, 40., .03, seed, "dense", 30., 30.,
             3.01, True, versions="fresh" if fresh else "same", calls=calls, streams=2,
             gain_margin_db=[design.margin_db,design.margin_db+.06], feedback_coupler=.78,
             stage_factory=stage,probe_profile=probe_profile)
    gain = min(stage_quantiles[0] for stage_quantiles in r["each_stage_heldout_gain_db_quantiles"])
    errors = r["native_two_stage_weighted_rms"]
    row=dict(id=key, config=settings, kind=kind, seed=seed, calls=calls, streams=2,
                energy_fj_mac_each_stage=r["actual_each_stage_fj"],
                energy_fj_mac_worst_stage=max(r["actual_each_stage_fj"]),
                stage_electrical_rails_fj_mac=r["actual_stage_rails_fj"],
                two_stage_relative_field_rms=errors, minimum_projection_gain_db=gain,
                gain_shortfall_db=max(0.,-gain),
                independent_evaluated_matrices=2*calls if fresh else 2,
                fits_sampled_targets=bool(gain>=0 and errors<=.10),
                native_output_teeth=design.width, pump_teeth=r["source_teeth"],
                pump_span_thz=r["source_span_thz"], visits_per_sfg=per_branch,
                dfg_visits=design.dfg_visits, installed_guides=design.branches+1,
                timing=timing, rate_gvec_s=1000/design.issue_ps, **ledger,
                elapsed_compute_seconds=time.time()-at, finished_utc=clock())
    row.update(fixed_area_metrics(design.width**2, row["rate_gvec_s"], ledger["area_mm2"]))
    if probe_profile:
        row["heldout_probe_profile"]=probe_profile
        for label in ("targeted_zero_field_rms","targeted_zero_field_max","ideal_cancelled_field_max"):
            if label in r:
                row[label]=r[label]
    return row


def geometries(budgets=DEFAULT_AREA_BUDGETS_MM2):
    choices = []
    # Include non-power-of-two widths and branch counts. Bandwidth caps apply
    # to the supplied mask and the 25 GHz pitch is fixed for this family.
    for width in (16,24,32,48,64,96):
        for branches in (1,2,3,4,6,8):
            if width % branches:
                continue
            for visits in (2,3,4,5):
                for period in (800,900,1000,1100,1200,1250,1400,1500,1600,1800,2000,
                               2250,2400,2500,2800,3000,3200,3600,4000,4500,5000,6000,8000):
                    for resident in (False,True):
                        try:
                            r = fourier_area(width, branches, period, visits, resident)
                        except ValueError:
                            continue
                        r.update(fixed_area_metrics(width**2, 1000/period, r["area_mm2"], budgets_mm2=budgets))
                        choices.append((Design(width,branches,period,visits,resident),r))
    return choices


def run(args):
    destination = args.output
    destination.mkdir(parents=True, exist_ok=False)
    deadline = datetime.fromisoformat(args.deadline_utc).timestamp()
    budgets = tuple(getattr(args, "area_budgets_mm2", DEFAULT_AREA_BUDGETS_MM2))
    choices = geometries(budgets)
    wide_pools = widest_geometry_pools(choices, budgets)
    catalogue = [dict(config=asdict(c),**area) for c, area in choices]
    save_json(destination/"geometry-screen.json", catalogue)
    default = [Design(48,3,1250,5,True,26.,140000,4.,.28),
               Design(48,2,2000,5,False,27.,140000,4.,.28),
               Design(32,2,1250,5,True,26.,140000,4.,.28),
               Design(64,4,1250,5,False,27.,200000,4.,.28),
               Design(24,2,900,3,False,27.,200000,4.,.22),
               Design(16,1,1750,5,True,25.,100000,4.,.28)]
    def valid_trial(c):
        try:
            fourier_area(c.width,c.branches,c.issue_ps,c.dfg_visits,c.resident)
            return True
        except ValueError:
            return False
    rng = random.Random(args.seed)
    warm = list(dict.fromkeys([rng.choice(pool) for pool in wide_pools] + [c for c in default if valid_trial(c)]))
    checked = set()
    finished,errors,pending = [],[],{}
    validations = set()

    def select():
        if warm:
            return warm.pop(0)
        trained = [r for r in finished if r["kind"]=="search"]
        axis = rng.randrange(1+len(budgets))
        if wide_pools and rng.random() < .2:
            base = rng.choice(rng.choice(wide_pools))
        elif trained and rng.random()<.52:
            # Alternate between the Pareto set and a density-first tournament.
            width = rng.choice(list({r["config"]["width"] for r in trained}))
            group = [r for r in trained if r["config"]["width"]==width]
            def rank(r):
                return (max(0., r["two_stage_relative_field_rms"]-.1)+
                        max(0.,-r["minimum_projection_gain_db"])/8.,
                        density_objectives(r)[axis],r["energy_fj_mac_worst_stage"])
            sample = rng.choices(group,k=5)
            winning = rng.choice(review_front(sample)) if rng.random()<.5 else min(sample,key=rank)
            base = Design(**winning["config"])
            if rng.random()<.45:
                near = [(c,a) for c,a in choices if c.width == base.width and
                        c.branches == base.branches and c.resident == base.resident]
                if near:
                    geom = rng.choice(near)[0]
                    base = replace(base,issue_ps=geom.issue_ps,dfg_visits=geom.dfg_visits)
        else:
            width = rng.choice((16,24,32,48,64,96))
            subtype = rng.choice((False,True))
            group = [(c,a) for c,a in choices if c.width==width and c.resident==subtype]
            choice = min(rng.choices(group,k=4),key=lambda v:density_objectives(v[1])[axis]) if rng.random()<.65 else rng.choice(group)
            base = choice[0]
        options = dict(gain_db=(24.,25.,26.,27.,28.,29.,29.5),
                       photons=(80000,100000,140000,180000,200000,260000),
                       slope=(1.,4.,4.,4.),margin_db=(.08,.16,.22,.30,.42,.55))
        if base.resident:
            options.update(weight_loss_db=(.1,.3,.8),tap=(.1,.25,.4))
        changes={k:rng.choice(options[k]) for k in rng.sample(list(options),rng.randint(1,3))}
        return replace(base,**changes)

    def next_probe():
        if len(finished)>=3 and (len(finished)+len(pending))%4==0:
            searched=[r for r in finished if r["kind"]=="search"]
            axis=rng.randrange(1+len(budgets))
            candidates=sorted(searched,
                              key=lambda r:(not r["fits_sampled_targets"],r["two_stage_relative_field_rms"]+
                                            max(0.,-r["minimum_projection_gain_db"])/8.,
                                            density_objectives(r)[axis],r["energy_fj_mac_worst_stage"]))
            if len(validations)%2 == 0:
                front=review_front(searched)
                rng.shuffle(front)
                candidates=front+candidates
            if len(validations)%3 == 0:
                candidates=capacity_nominees(searched, budgets)+candidates
            for record in candidates:
                kind = "fresh_matrix_panel" if not record["config"]["resident"] else "independent_matrix_panel"
                if (record["id"],kind) not in validations:
                    validations.add((record["id"],kind))
                    return Design(**record["config"]),args.seed+4931,4 if kind=="fresh_matrix_panel" else 32,kind
        while True:
            design=select()
            if design not in checked:
                checked.add(design)
                return design,args.seed,16,"search"

    def snapshot(done):
        save_json(destination/"status.json",dict(complete=done,updated_utc=clock(),
                  deadline_utc=args.deadline_utc,workers=args.workers,geometry_schedules=len(choices),
                  loaded_probes=len(finished),
                  independent_panels=sum(r["kind"]!="search" for r in finished),
                  sampled_passes=sum(r["fits_sampled_targets"] for r in finished),
                  process_errors=len(errors),dispatched_in_flight=len(pending)))
    snapshot(False)
    with (destination/"trials.jsonl").open("x",buffering=1) as out, ProcessPoolExecutor(args.workers) as pool:
        while time.time()<deadline or pending:
            while len(pending)<args.workers and time.time()<deadline:
                job=next_probe()
                pending[pool.submit(run_probe,*job)] = job
            if not pending:
                break
            completed,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for f in completed:
                job=pending.pop(f)
                try:
                    row=f.result()
                    if budgets != DEFAULT_AREA_BUDGETS_MM2:
                        row.update(fixed_area_metrics(row["config"]["width"]**2, row["rate_gvec_s"],
                                                      row["area_mm2"], budgets_mm2=budgets))
                    finished.append(row)
                except Exception as exc:
                    row=dict(kind="error",config=asdict(job[0]),error=repr(exc),finished_utc=clock())
                    errors.append(row)
                    if len(errors)>5 and len(errors)>len(finished):
                        raise
                out.write(json.dumps(row,default=scalar,allow_nan=False,separators=(",",":"))+"\n")
            snapshot(False)
    snapshot(True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--deadline-utc",required=True)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--seed",type=int,default=261127)
    parser.add_argument("--area-budgets-mm2", type=float, nargs="+", default=DEFAULT_AREA_BUDGETS_MM2)
    run(parser.parse_args())
