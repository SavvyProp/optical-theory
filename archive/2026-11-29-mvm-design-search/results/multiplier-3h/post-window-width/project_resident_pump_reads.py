"""Amortize a cold start over repeated vectors in a fixed-mask, single-band DFG circuit."""

import argparse
import json
from pathlib import Path


def project(path, vectors):
    case = json.loads(path.read_text())
    reads = case["calls"]
    if case["W_sequence"] != "same" or reads <= 1 or case["l"] != 1:
        raise ValueError("Requires a resident matrix, one terminal band, and at least two reads")
    extra_db = case["terminal_calendar"]["extra_db_per_trip"]
    inter_vector_db = case.get("pump_return_loss_db_between_compatible_reads", 0.8)
    dfg_loss_db = inter_vector_db + (case["tm"] - 1) * (0.3 + extra_db)
    # Terminal.apply replenishes a fixed tone after each lossy pump return.
    refill_fraction = 1 - 10 ** (-dfg_loss_db / 10)
    projections = []
    for rails in case["actual_stage_rails_fj"]:
        # ControlledBank launches the full programmed mask on its first use.
        # Its mean-exit calibration fixes the coherent drive on later reads.
        sfg_cold = rails["cold_weight"]
        sfg_refill = (reads * rails["weight"] - sfg_cold) / (reads - 1)
        dfg_cold = reads * rails["terminal"] / (1 + (reads - 1) * refill_fraction)
        dfg_refill = refill_fraction * dfg_cold
        amp_mean = rails["signal_amplifier"]
        steady = sfg_refill + dfg_refill + amp_mean
        cold_overhead = sfg_cold + dfg_cold - sfg_refill - dfg_refill
        projections.append({
            "sample_total": rails["weight"] + rails["terminal"] + amp_mean,
            "sample_amplifier_mean": amp_mean,
            "sfg_cold": sfg_cold,
            "sfg_refill": sfg_refill,
            "dfg_cold": dfg_cold,
            "dfg_refill": dfg_refill,
            "projected_dfg_mean": dfg_refill + (dfg_cold - dfg_refill) / vectors,
            "projected_total_mean": steady + cold_overhead / vectors,
            "projected_infinite_vector_mean": steady,
        })
    return {"sample": path.name, "sample_vectors": reads, "seed": case["seed"],
            "dfg_visits_per_vector": case["tm"], "dfg_pre_gate_target": case["eta"],
            "dfg_round_trip_pump_loss_db": dfg_loss_db, "stages": projections}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, nargs="+")
    parser.add_argument("--vectors", type=int, default=1000)
    args = parser.parse_args()
    if args.vectors < 1:
        parser.error("Vector count must be positive")
    print(json.dumps({
        "vectors_per_matrix": args.vectors,
        "units": "electrical fJ per useful real MAC",
        "assumptions": ("Reuses the same programmed matrix, time slots and native readout in each case. "
                        "The model charges one cold pump launch followed by identical refill drives. "
                        "For longer runs the amplifier energy per vector is held at the sample mean. "
                        "No long-sequence gain or field precision is inferred from these energy projections."),
        "cases": [project(path, args.vectors) for path in args.samples],
    }, indent=2, allow_nan=False))
