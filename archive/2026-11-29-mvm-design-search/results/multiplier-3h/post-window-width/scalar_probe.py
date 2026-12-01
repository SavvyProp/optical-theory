"""Run one native single-polarization, single-lane ordinary SFG width probe."""
import argparse
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import sys

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent / "semantic/sfg"))
from integrated_native import Stage, case
from interleaved_loops import clearance_calendar

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("width", type=int)
    ap.add_argument("branches", type=int)
    ap.add_argument("weight_sequence", choices=("fresh","same"))
    ap.add_argument("calls", type=int)
    ap.add_argument("--slope", type=float, default=1.)
    ap.add_argument("--gain-db", type=float, default=27.)
    ap.add_argument("--brightness", type=float, default=150_000.)
    ap.add_argument("--dfg-visits", type=int, default=2,
                    help="Visits to the same fixed-tone DFG output guide per vector")
    ap.add_argument("--dfg-target", type=float, default=.65,
                    help="Single-band DFG target power transfer before the terminal gates")
    ap.add_argument("--saturation-pj", type=float, default=10.,
                    help="Output amplifier saturation energy in pJ")
    ap.add_argument("--gain-margin-db", type=float, default=0.)
    ap.add_argument("--return-coupler", type=float, default=.72)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--rate-mvec", type=float, default=1000.,
                    help="Vector rate in millions per second")
    args = ap.parse_args()
    if args.rate_mvec <= 0:
        ap.error("Vector rate must be positive")
    if args.dfg_visits <= 0:
        ap.error("DFG visits must be positive")
    if not 0 < args.dfg_target <= 1:
        ap.error("DFG target power transfer must lie in (0, 1]")
    period_ns = 1000 / args.rate_mvec
    target_transfer = args.dfg_target
    try:
        dfg_clock = clearance_calendar(args.dfg_visits, 40., 12., period=1000 * period_ns, db_cm=.03)
    except ValueError as error:
        ap.error(f"DFG loop timing: {error}")
    # Both fields incur this loss between rotations. The transfer target in
    # serial_terminal.design is defined before the separately charged gates.
    loss_per_return_db = .25 + dfg_clock["extra_db_per_trip"]
    max_transfer = 10 ** (-loss_per_return_db * (args.dfg_visits - 1) / 10)
    if max_transfer < target_transfer:
        ap.error(f"At {args.dfg_visits} visits the single-band DFG pre-gate transfer "
                 f"is at most {max_transfer:.2%}, below the {target_transfer:.0%} design target")
    return_loss_db = .8 * period_ns
    gain_memory = .35 ** period_ns
    stage = partial(Stage, vector_period_ps=1000 * period_ns, pump_return_loss_db=return_loss_db)
    # Match the campaign's N72 single-lane native comparator: same headroom,
    # photon brightness, calibrated gain, filters, terminal and seed.
    result = case(args.width, args.branches, 1, args.dfg_visits, args.gain_db, args.brightness, args.slope,
                  target_transfer, .03, 40., .03, args.seed, "dense", args.saturation_pj, 30., 3.01, True,
                  versions=args.weight_sequence, calls=args.calls, streams=3,
                  gain_margin_db=args.gain_margin_db, feedback_coupler=args.return_coupler,
                  stage_factory=stage, amplifier_recovery_persistence=gain_memory)
    result["recorded_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result["native_pitch_ghz"] = 25
    result["dfg_pre_gate_maximum_transfer"] = max_transfer
    suffix = ""
    if (args.gain_db, args.brightness, args.gain_margin_db, args.return_coupler, args.seed) != (27.,150_000.,0.,.72,101):
        suffix = (f"-gain{args.gain_db:g}-photons{args.brightness:g}-margin{args.gain_margin_db:g}"
                  f"-return{args.return_coupler:g}-seed{args.seed}")
    if args.saturation_pj != 10.:
        suffix += f"-sat{args.saturation_pj:g}pj"
    if args.dfg_visits != 2:
        suffix += f"-dfg{args.dfg_visits}"
    if target_transfer != .65:
        suffix += f"-eta{target_transfer:g}"
    if args.rate_mvec != 1000.:
        suffix += f"-{args.rate_mvec:g}mvec"
        result.update(rate_million_vectors_per_second=args.rate_mvec,
                      pump_return_loss_db_between_compatible_reads=return_loss_db,
                      amplifier_recovery_persistence=gain_memory)
    name = f"n{args.width}-k{args.branches}-{args.weight_sequence}{args.calls}-{args.slope:g}x{suffix}.json"
    (folder / name).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
