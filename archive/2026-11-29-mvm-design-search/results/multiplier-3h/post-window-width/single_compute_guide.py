"""Compare a recirculating scalar SFG guide and native DFG guide at flexible vector rates."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent / "semantic/sfg"))
from integrated_native import Stage, case


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guides", type=int, default=1)
    parser.add_argument("--bands", type=int, choices=(1, 2), required=True)
    parser.add_argument("--rate-mvec", type=int, required=True)
    parser.add_argument("--slope", type=int, choices=(1, 4), default=4)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--gain-db", type=float, default=25.)
    parser.add_argument("--gain-margin-db", type=float, default=0.)
    parser.add_argument("--photons", type=float, default=100000.)
    args = parser.parse_args()
    if args.rate_mvec <= 0 or args.guides <= 0:
        parser.error("Rate and guide count must be positive.")
    interval_ns = 1000 / args.rate_mvec
    loss_db = .8 * interval_ns
    recovery = .35 ** interval_ns
    stage = partial(Stage, vector_period_ps=1000 * interval_ns, pump_return_loss_db=loss_db)
    result = case(48, args.guides, args.bands, 4, args.gain_db, args.photons, args.slope, .65,
                  .03, 40., .03, args.seed, "dense", 10., 28., 3.01, True,
                  stage_factory=stage, amplifier_recovery_persistence=recovery,
                  gain_margin_db=args.gain_margin_db)
    result.update(rate_million_vectors_per_second=args.rate_mvec,
                  pump_return_loss_db_between_compatible_reads=loss_db,
                  amplifier_recovery_persistence=recovery,
                  scheduling_scope="Separate SFG and DFG guides, multiple packets in flight.",
                  storage_assumption="Equivalent passive pump storage loss of 0.8 dB per ns including the longer interval between columns; signal amplifier log-gain memory decays as 0.35 per ns. These are extrapolations from the 1 GHz benchmark.",
                  exclusions="Prepared optical weights; no electrical shaper/control, calibration or amplifier standby charge.")
    suffix = ""
    if (args.gain_db, args.gain_margin_db, args.photons) != (25., 0., 100000.):
        suffix = f"-gain{args.gain_db:g}-margin{args.gain_margin_db:g}-photons{args.photons:g}"
    name = f"n48-k{args.guides}-l{args.bands}-{args.rate_mvec}mvec-{args.slope}x-seed{args.seed}{suffix}.json"
    (folder / name).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
