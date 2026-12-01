"""Replay tight-003 with a fixed increment to the second native output amplifier."""

import json
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from simultaneous import run


HERE = Path(__file__).resolve().parent
PARENT = HERE / "tight-003.json"
OUT = HERE / "followup-gain-trim.json"
TRIM_DB = 0.12


def measurement(record, increment_db):
    raw = record["raw"]
    return dict(
        seed=record["params"]["seed"],
        extra_stage_two_gain_db=increment_db,
        commanded_margins_db=record["params"]["margins"],
        stage_minimum_projected_gain_db=[
            quantiles[0] for quantiles in raw["each_stage_heldout_gain_db_quantiles"]
        ],
        fraction_columns_nonnegative=raw["fraction_columns_nonnegative_projected_gain"],
        two_stage_native_rms=record["rms"],
        electrical_core_fj_mac_per_stage=record["core_fj_mac"],
        electrical_fj_mac_rails_per_stage=raw["actual_stage_rails_fj"],
        calls_per_stream=raw["calls"],
        independent_streams=raw["independent_streams"],
        applied_amplifier_bias_db=raw["calibration_bias_db"],
        outside_native_dfg_power_fraction=record["omitted_native_sideband_power_fractions"],
    )


def simulate(settings):
    seed, increment_db = settings
    params = json.loads(PARENT.read_text())["params"]
    params["seed"] = seed
    params["margins"][1] += increment_db
    params["out"] = ""
    return measurement(run(Namespace(**params)), increment_db)


if __name__ == "__main__":
    parent = json.loads(PARENT.read_text())
    records = [measurement(parent, 0.)]
    with ProcessPoolExecutor(max_workers=3) as workers:
        records.extend(workers.map(simulate, [(101, TRIM_DB), (36117, 0.), (36117, TRIM_DB)]))
    report = dict(
        scope="Follow-up after the one-hour campaign. Frozen tight-003 settings, "
              "row-normalized dense real matrices and inputs. Original and independent "
              "matrix pairs each use 24 calls and three independent streams. "
              "Identical matrix, input and simulated noise draws within each matched pair. "
              "The fixed change applies only to the second native output amplifier's "
              "calibration margin. Native-mode projection and all original omissions apply.",
        parent=PARENT.name,
        measurements=records,
    )
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
