"""Enumerate stationary arbitrary dense tiles with native optical handoff and collision-checked frames."""
import csv
import gzip
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARAM = ROOT / "results/spatial-awgr-4h/parametric"
sys.path.insert(0, str(PARAM))
from stationary_opa import OPA, audit
from stationary_geometry import geometry
from bank_geometry import schedule

SOURCE_TEETH = 516
SOURCE_SPAN_GHZ = 6500
MIN_CLOCK, MAX_CLOCK = 120., 400.
GATE_LENGTH = 1.9
FIT_GUARD = 2
RANKS = (1, 2, 3, 4, 6, 8)
PITCHES = (12.5, 16., 20., 24., 25., 32., 40., 50., 64., 100.)
FROZEN = json.loads((PARAM / "size-refine-96-fixed.json").read_text())
OPA_CARD = OPA(**FROZEN["o"])


@lru_cache(maxsize=32768)
def frames(teeth, lanes, pitch):
    """Uniform starts are a co-prime slot lattice. Solve each minimum clock first."""
    visits = teeth // lanes
    word = 1000 / pitch
    walk = word / teeth
    width = word + (visits-1)*walk
    variants = {}
    for clear in range(1, 5):
        frame = visits + clear
        for streams in range(1, 9):
            if math.gcd(frame, streams) != 1:
                continue
            # Consecutive base event indices differ by the inverse of streams modulo frame.
            advance = pow(streams, -1, frame)
            reverse_walk = max(min(j, visits)-min((j+advance) % frame, visits)
                               for j in range(frame))
            min_lap = max(MIN_CLOCK, streams*(8+width+reverse_walk*walk),
                          streams*(2*word+8)/frame)
            thresholds = {math.ceil((min_lap-1e-9)*2)/2}
            # Retain baseline clock where supported, so frozen loaded cases can be located.
            nominal = 4000/pitch
            if nominal >= min_lap-1e-9:
                thresholds.add(nominal)
            for clock in thresholds:
                if clock > MAX_CLOCK:
                    continue
                item = (clock, frame*clock/streams, clear, streams)
                key = (clock, round(item[1], 10))
                if key not in variants or clear < variants[key][2]:
                    variants[key] = item
    # For a given minimum clock, larger period is dominated in throughput and uses identical area.
    kept = {}
    for item in sorted(variants.values(), key=lambda x: (x[0], x[1])):
        if item[0] not in kept:
            kept[item[0]] = item
    # Include 4000/pitch nominal for comparisons even when a faster point dominates.
    candidates = []
    best_period = math.inf
    for item in kept.values():
        if item[1] < best_period-1e-6 or abs(item[0]-4000/pitch)<1e-9:
            candidates.append(item)
        best_period = min(best_period, item[1])
    return candidates


def source_pitch(teeth):
    # Include the fastest 0.5 GHz grid point that fits the per-guide source.
    limit = SOURCE_SPAN_GHZ / (2*teeth+2)
    return sorted(p for p in set(PITCHES) | {min(100., math.floor(2*limit)/2)}
                  if 12.5 <= p <= limit+1e-10)


def row(n, h, lanes, teeth, pitch, dark, frame):
    clock, period, clear, streams = frame
    v = teeth // lanes
    geo = geometry(h, lanes, teeth, lanes, pitch, clock, GATE_LENGTH, 1)
    if not geo:
        return None
    geo['issue_ps'] = period
    layout = audit(geo, OPA_CARD, None)
    if not layout['positive_synchronous_pump_storage']:
        return None
    area = layout['occupied_optical_mm2']
    tops = 2*n*n/period
    guides = h*h*lanes
    total_visits = h*h*teeth
    addresses = 2*teeth - 1 + 2*FIT_GUARD
    gate_pj = (geo['sum_gate_on_ps_per_vector'] + 2*h*FROZEN['opts']['restorer_read_margin_ps'])/50
    gain = FROZEN['opts']['gain_db']
    # In the ideal weak Fourier model, ||W||_F^2 = n even with a padded isometric code.
    # This archived seed formula is a prior on matrix pump and gate costs. It does not
    # include the terminal gain supply, finite gate leakage, nonlinear depletion or noise.
    incident = 2*n*h*h*lanes**2/teeth * 10**((.15*v + 2.2-gain)/10)/(.032*pitch/25)
    recoupler = .84
    ret = 10**(-1.08/20)
    cold = incident / (1-recoupler**2)
    warm = incident*(1-recoupler*ret)**2/(1-recoupler**2)
    prior = (gate_pj + (cold+95*warm)/(96*.25))*1000/n**2
    return dict(n=n, rails=h, logical_max=math.ceil(n/h) if n%h==0 else (math.ceil(n/h)+1)//2*2,
                teeth=teeth, reserved_slots=dark, lanes=lanes, pitch=pitch, clock=clock,
                visits=v, clear=clear, streams=streams, issue_ps=period, tops=tops, area=area,
                density=tops/area, guides=guides, restorers=h, output_fanin=h*lanes, input_fanout=h,
                fast_sites=geo['fast_control_loads'], pump_teeth=addresses, pump_span_THz=(addresses-1)*pitch/1000,
                guide_transits=total_visits, macs_per_guide_transit=n*n/total_visits,
                simultaneous_tooth_slots=addresses*guides, programmed_tooth_slots=addresses*total_visits,
                gate_only_fj=gate_pj*1000/n**2, prior_gates_and_matrix_pump_fj=prior)


def hrows(n):
    for h in range(1, math.ceil(n/32)+1):
        d = 2 * math.ceil(n/(2*h))
        for dark in (4,0):
            for lanes in RANKS:
                step = math.lcm(2, lanes)
                first = math.ceil((d+dark)/step)*step
                # Four offsets explore the scheduling/packing discontinuities.
                for teeth in range(first, min(first+4*step,257), step):
                    if 2*teeth-1+2*FIT_GUARD>SOURCE_TEETH:
                        continue
                    for pitch in source_pitch(teeth):
                        for frame in frames(teeth,lanes,pitch):
                            r = row(n,h,lanes,teeth,pitch,dark,frame)
                            if r:
                                yield r


def best_rows(rows):
    candidates = [r for r in rows if r['reserved_slots']==4]
    frontier = []
    best_tops = -1
    for r in sorted(candidates,key=lambda x:(x['area'],-x['tops'])):
        if r['tops'] > best_tops + 1.e-6:
            frontier.append(r)
            best_tops = r['tops']
    broad25 = [r for r in candidates if 24<=r['pitch']<=25]
    fsmall = [r for r in candidates if r['teeth']<=132]
    return frontier, dict(
        min_area=min(candidates,key=lambda x:(x['area'],-x['tops'])),
        density=max(candidates,key=lambda x:x['density']),
        weak_pump_gate_seed=min(candidates,key=lambda x:(x['prior_gates_and_matrix_pump_fj'],-x['density'])),
        tooth_count_under_132_max_density=max(fsmall,key=lambda x:x['density']),
        at_24_to_25_GHz_max_density=max(broad25,key=lambda x:x['density']),
        no_dark_min_area=min((r for r in rows if r['reserved_slots']==0),key=lambda x:(x['area'],-x['tops'])),
        best_density_by_lane={str(l):max((r for r in candidates if r['lanes']==l),key=lambda x:x['density']) for l in RANKS})


def validated(r):
    s=schedule(1,r['lanes'],1,r['pitch'],r['clock'],r['streams'],clear=r['clear'],
               native_F=r['teeth'],visits=r['visits'],final_return=True)
    if not (s['schedule_ok'] and s['uniform_starts'] and math.isclose(s['issue_ps'],r['issue_ps'])):
        raise ValueError(('clock mismatch',r,s))
    return dict(r,minimum_signal_guard_ps=s['minimum_signal_guard_ps'],
                minimum_ingress_guard_ps=s['minimum_ingress_guard_ps'])


def controls(n):
    out=[]
    h=n//128
    for l in (2,3,4):
        for c,j in ([(1,2)] if l!=4 else [(1,1),(2,2)]):
            p=24.;clock=4000/p
            x=row(n,h,l,132,p,4,(clock,(132//l+c)*clock/j,c,j))
            out.append(validated(x))
    return out


def report():
    summary = {}
    all_frontiers = []
    for n in (1024,2048):
        rows=list(hrows(n))
        front,best=best_rows(rows)
        checked={k:validated(v) for k,v in best.items() if k!='best_density_by_lane'}
        checked['best_density_by_lane']={k:validated(v) for k,v in best['best_density_by_lane'].items()}
        budgets={}
        for b in (50,100,250,500,1000,2000):
            feasible=[r for r in rows if r['reserved_slots']==4 and r['area']<=b]
            budgets[b]=dict(single_max_tops=max([r['tops'] for r in feasible],default=0.),
                            packed_max_tops=max([math.floor(b/r['area'])*r['tops'] for r in feasible],default=0.))
        encoded={k for r in rows if r['reserved_slots']==4 for k in [(r['rails'],r['teeth'],r['lanes'],r['pitch'])]}
        summary[n]=dict(rows=len(rows),four_dark_rows=sum(r['reserved_slots']==4 for r in rows),
                        four_dark_distinct_optical_geometries=len(encoded),pareto_rows=len(front),
                        choices=checked,capacity_budgets=budgets,earlier_fixed_clock=controls(n))
        all_frontiers.extend(validated(r) for r in front)
        print(n,'schedules',len(rows),'front',len(front),flush=True)
        for key,r in checked.items():
            if key!='best_density_by_lane':
                print(key,tuple(round(r[k],3) for k in ('rails','lanes','teeth','pitch','clock','streams','clear','area','tops','density','prior_gates_and_matrix_pump_fj')),flush=True)
    with (HERE/'area-throughput-frontier.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=all_frontiers[0].keys())
        w.writeheader();w.writerows(all_frontiers)
    (HERE/'shortlist.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    report()
