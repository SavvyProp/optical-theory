"""Replay a proposed single-array operating point with two same-matrix lanes."""
import argparse
import json
import math
from pathlib import Path

from two_lanes import main


def cli():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",type=Path,required=True,help="An existing single-array campaign config.")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--pairs",type=int,default=4)
    ap.add_argument("--guide-slices",type=int,default=6)
    ap.add_argument("--challenge",choices=("dense","focus","independent-focus"),default="dense")
    ap.add_argument("--chip-seed-shift",type=int,default=98123)
    ap.add_argument("--independent-returns",action="store_true",help="Matched two-array reference.")
    ap.add_argument("--interguide-db",type=float,default=.75)
    ap.add_argument("--interguide-gdd-ps2",type=float,default=.001)
    ap.add_argument("--timing-rms-fs",type=float,default=5.)
    ap.add_argument("--carrier-phase-rms",type=float,default=.02)
    ap.add_argument("--second-row-boost-db",type=float,default=None,
                    help="Defaults to compensating high-band propagation of guide A plus the local link.")
    ap.add_argument("--per-guide-phase-trim",action="store_true")
    ap.add_argument("--joint-compile",action="store_true",help="Prepare one pump mask using the two static device calibrations.")
    ap.add_argument("--unregistered-static-phases",action="store_true",
                    help="Uniform as-fabricated path phases. Per-guide phase trim can register them.")
    ap.add_argument("--register-static-path",action="store_true",
                    help="Pilot-register the path phase without changing each matrix's mask.")
    ap.add_argument("--trim-hold-mw-per-site",type=float,default=0.,
                    help="Incremental holding and lock electricity per one of the 128 local high-band sites.")
    ap.add_argument("--residual-static-rms-rad",type=float,default=0.,
                    help="Remaining RMS error in the 128 static path phases.")
    ap.add_argument("--second-eta-scale",type=float,default=1.,
                    help="Robustness test multiplying only lane B's normalized efficiency.")
    ap.add_argument("--second-walkoff-scale",type=float,default=1.,
                    help="Multiplier on both native-to-pump group-index differences in lane B.")
    ap.add_argument("--second-qpm-rad-mm",type=float,default=0.,
                    help="Additional uniform phase mismatch of the second guide.")
    ap.add_argument("--native-selector-er-db",type=float,
                    help="Each drop/add extinction for native light leaking onto the high-band handoff.")
    ap.add_argument("--native-interguide-db",type=float,default=.25)
    ap.add_argument("--native-phases-aligned",action="store_true")
    ap.add_argument("--charge-selector-loss-extra",action="store_true",
                    help="Add selector through loss over and above the measured native return budget.")
    a=ap.parse_args()
    single=json.loads(a.config.read_text())
    if a.pairs < 2:
        ap.error("At least two independent vector pairs are needed for a cold/hot cost.")
    if min(a.interguide_db,a.timing_rms_fs,a.carrier_phase_rms,a.residual_static_rms_rad,a.trim_hold_mw_per_site)<0:
        ap.error("Passive route loss and jitter must be nonnegative.")
    if min(a.second_eta_scale,a.second_walkoff_scale)<=0:
        ap.error("The efficiency and walkoff multipliers must be positive.")
    if a.native_interguide_db<0 or (a.native_selector_er_db is not None and a.native_selector_er_db<0):
        ap.error("Specify nonnegative link loss and selector extinction.")
    single.pop("two_lanes",None)
    single.update(calls=2*a.pairs,seed=a.seed,challenge="focus" if a.challenge=="focus" else "dense",
                  integrator="gauss",guide_slices=a.guide_slices)
    cards=json.loads((Path(__file__).resolve().parents[1]/"materials/cards.json").read_text())
    guide_loss=cards[single["material_card"]]["high_db_cm"]*single["length_mm"]/10
    if a.second_row_boost_db is None:
        boost=0. if a.independent_returns else a.interguide_db+guide_loss-10*math.log10(a.second_eta_scale)
    else:
        boost=a.second_row_boost_db
    link=dict(independent_returns=a.independent_returns,joint_compile=a.joint_compile,loss_db=a.interguide_db,
              gdd_ps2=a.interguide_gdd_ps2,second_row_boost_db=boost,chip_seed_shift=a.chip_seed_shift,
              residual_timing_rms_fs=a.timing_rms_fs,residual_carrier_phase_rms=a.carrier_phase_rms,
              per_guide_phase_trim=a.per_guide_phase_trim,second_eta_scale=a.second_eta_scale,
              second_walkoff_scale=a.second_walkoff_scale,second_qpm_rad_mm=a.second_qpm_rad_mm,
              workload=a.challenge,native_selector_er_db=a.native_selector_er_db,
              native_interguide_db=a.native_interguide_db,native_phases_aligned=a.native_phases_aligned,
              charge_selector_loss_extra=a.charge_selector_loss_extra,
              unregistered_static_phases=a.unregistered_static_phases,residual_static_rms_rad=a.residual_static_rms_rad,
              register_static_path=a.register_static_path,trim_hold_mw_per_site=a.trim_hold_mw_per_site)
    result=main(single,link)
    a.out.write_text(json.dumps(result,allow_nan=False,indent=1)+"\n")
    print(a.out,[round(s["fj_mac"],2) for s in result["stages"]],flush=True)


if __name__=="__main__":
    cli()
