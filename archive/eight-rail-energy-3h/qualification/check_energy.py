"""Independent optical/electrical and timing check for the matched qualification cases."""
import json
import math
from pathlib import Path
from statistics import fmean
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pricing_bridge import reprice_document
MACS = 1024**2
RAILS = 8


def check_stage(stage, settings):
    meter = stage["raw_meter"]
    ledger = stage["ledger"]
    fractions = ledger["delivery"]
    u = settings["feedback"]
    uc = settings["amplifier_feedback"]
    c, *hot = meter["weight_source_optical_pj"]
    h = fmean(hot)
    reads = settings["reads"]
    life = settings["amplifier_reads"]
    # Independently recover both amplifier launches from the *old* gain-cell
    # output and its measured first internal pulse energy, across eight rails.
    restored = []
    drift = {}
    for bank in ("row", "input"):
        trace = meter[bank + "_reservoir_trace"]
        if not trace:
            continue
        first = trace[0]
        cold = RAILS * first["incident_optical_pj_per_rail"] / (1 - uc**2)
        average_2048 = first["restorer_wall_pj"] * .25
        feed = (life * average_2048 - cold)/(life - 1)
        assert math.isclose(cold, meter[bank]["cold_source_optical_pj"], rel_tol=1e-10)
        assert math.isclose(feed, meter[bank]["hot_source_optical_pj"], rel_tol=1e-10)
        assert all(math.isclose(x["restorer_wall_pj"], first["restorer_wall_pj"], rel_tol=1e-12) for x in trace)
        restored.append((cold, feed))
        early = first["incident_optical_pj_per_rail"]
        incident = [x["incident_optical_pj_per_rail"] for x in trace]
        returned = [x["all_return_optical_pj_per_rail"] for x in trace]
        drift[bank] = dict(incident_cold_pj_rail=early,
                           mean_incident_last3_pj_rail=fmean(incident[-3:]),
                           change_last3_vs_cold_pct=100*(fmean(incident[-3:])/early-1),
                           incident_min_max_pj_rail=[min(incident), max(incident)],
                           extracted_or_dissipated_fraction_mean=fmean(1-b/a for a,b in zip(incident,returned)))
    assert math.isclose(c*(1-u*u), meter["weight_incident_optical_pj"][0], rel_tol=1e-10)
    rf_wall = stage["gate_pj"]
    weight_factor = fractions["weight_electric_to_optical"]
    amp_factor = fractions["amplifier_electric_to_optical"]
    assert math.isclose(rf_wall*.65, meter["rf_line_pj"])

    def price(nw, na, cold_weight=c):
        wm = h if nw is None else h+(cold_weight-h)/nw
        amps = sum(hp if na is None else hp+(cp-hp)/na for cp,hp in restored)
        return (wm/weight_factor + amps/amp_factor + rf_wall)*1000/MACS

    reported = price(reads, life)
    assert math.isclose(reported, ledger["total_fj_mac"], rel_tol=1e-10)
    # Independent, zero-mean old and new matrices have zero expected cross term
    # for coherent overwrite. Only use as a packet-transition sensitivity.
    roundtrip = 10.**(-settings["return_db"]/10)
    residual = fmean(meter["weight_exit_optical_pj"])
    coherent_overwrite_optical_pj = u**2 * roundtrip * residual / (1-u**2)
    return dict(
        reference_fj_mac=reported,
        watts_at_full_use=reported*MACS*1e-6/meter["issue_ns"],
        workload_fj_mac=dict(all_cold=price(1, 1), fresh_weights_maintained_amplifiers=price(1, life),
                             same_weights_96_all_pumps_reset_every_96=price(96, 96),
                             same_weights_96_all_pumps_reset_every_16=price(96, 16),
                             same_weights_96_all_pumps_reset_every_3=price(96, 3),
                             same_weights_96_amplifiers_2048=price(96, 2048),
                             same_weights_2048_amplifiers_2048=price(2048, 2048),
                             fully_warm=price(None, None)),
        hot_weights_minmax_optical_pj=[min(hot), max(hot)],
        mean_guide_weight_energy_retained=residual/fmean(meter["weight_incident_optical_pj"]),
        unchecked_coherent_overwrite_penalty_fj_mac_at_96=coherent_overwrite_optical_pj*1000/MACS/96/weight_factor,
        amplifier_trace=drift, field_error=stage["whole_record_rms"], min_local_gain_db=stage["min_local_gain_db"])


def schedule():
    visits, native_lap_ps, clear, streams = 66, 200., 1, 2
    wheel = visits + clear
    slot_ps = native_lap_ps / streams
    issue = wheel*slot_ps
    slot_ids = [j*streams % wheel for j in range(visits)]
    assert len(set(slot_ids)) == visits
    assert all((issue + j*native_lap_ps) % issue == i*slot_ps for j,i in enumerate(slot_ids))
    return dict(weight_period_ps=issue, superframe_ps=issue*streams, subslot_ps=slot_ps,
                slots_in_return=wheel, distinct_weight_slots=len(set(slot_ids)),
                empty_slot_zero_based=sorted(set(range(wheel))-set(slot_ids)),
                fiber_length_m_with_45ps_chip_allowance=(issue-45)*.000299792458/1.47,
                sequential_mvm_read_rate_hz=1e12/issue,
                useful_real_macs_per_second=MACS*1e12/issue,
                same_mask_return_per_issued_vector=1, guide_service_events_per_vector=128*visits)


def physical_gate_energy(drive):
    # The qualification bank uses groups of two identical electrodes each.
    local, guard, shutter = drive["waveforms"]
    release, = drive["partial_release_waveforms"]
    assert all(p["source_terms"]==2 for p in (local,guard,release,shutter))
    return (64*(2*local["wall_pj"]+guard["wall_pj"]+release["wall_pj"])
            + 4*(guard["wall_pj"]+shutter["wall_pj"]))


if __name__ == "__main__":
    evidence = {}
    for case in ("current", "original_paths", "no_input", "residence16"):
        path = HERE/(case+".json")
        if path.exists():
            run = reprice_document(json.loads(path.read_text()))
            independent_rf = physical_gate_energy(run["rf_driver"])
            assert all(math.isclose(stage["gate_pj"],independent_rf) for stage in run["stages"])
            evidence[case] = [check_stage(s, run["settings"]) for s in run["stages"]]
    out = dict(schedule=schedule(), cases=evidence)
    (HERE/"accounting-check.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
