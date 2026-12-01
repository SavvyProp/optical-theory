"""Compare DFG read-pump cold fills on matched loaded 64-wide Fourier MVM streams."""
import json
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import simultaneous
from inverse_program import COUPLING, PUMP_PHOTON_FJ

HERE = Path(__file__).resolve().parent
SEEDS = (101, 36117)
CALLS = 96
WEIGHT_LIFETIME = 24


def simulate(setting):
    seed, read_lifetime = setting

    class ScheduledStage(simultaneous.Fold):
        def before(self, x, fresh=False):
            if self.j and self.j % read_lifetime == 0:
                self.term.past = None
            return super().before(x, fresh=fresh or self.j % WEIGHT_LIFETIME == 0)

    p = json.loads((HERE / "tight-003.json").read_text())["params"]
    p.update(seed=seed, calls=CALLS, out="")
    p["margins"][1] += 0.12
    with patch.object(simultaneous, "Fold", ScheduledStage):
        result = simultaneous.run(Namespace(**p))
    raw = result["raw"]
    return dict(seed=seed, weight_fill_interval=WEIGHT_LIFETIME, read_tone_fill_interval=read_lifetime,
                vectors_per_stream=CALLS, independent_streams=raw["independent_streams"],
                core_fj_mac=result["core_fj_mac"], rails=raw["actual_stage_rails_fj"],
                two_stage_native_field_rms=result["rms"],
                minimum_projected_gain_db=[q[0] for q in raw["each_stage_heldout_gain_db_quantiles"]],
                gain_fraction_nonnegative=raw["fraction_columns_nonnegative_projected_gain"],
                applied_amplifier_bias_db=raw["calibration_bias_db"],
                readout_outside_native_power_fraction=result["omitted_native_sideband_power_fractions"],
                per_input_group_rms=raw["per_column_group_error"])


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as workers:
        records = list(workers.map(simulate, [(seed, duration) for seed in SEEDS for duration in (24, CALLS)]))

    settings = json.loads((HERE / "tight-003.json").read_text())["params"]
    loss_fraction = 1 - 10**(-settings["tone_loss"]/10)
    cold_tone_photons = 2 * settings["angle"]**2 / (COUPLING**2 * settings["slope"])
    cold_read_fj_mac = cold_tone_photons * PUMP_PHOTON_FJ / (.25 * settings["width"]**2)
    for reference, retained in zip(records[::2], records[1::2]):
        assert reference["applied_amplifier_bias_db"] == retained["applied_amplifier_bias_db"]
        assert reference["rails"][0]["weight"] == retained["rails"][0]["weight"]
        assert reference["per_input_group_rms"][:24] == retained["per_input_group_rms"][:24]
        for row in (reference, retained):
            interval = row["read_tone_fill_interval"]
            predicted = cold_read_fj_mac * (loss_fraction + (1-loss_fraction)/interval)
            for rails in row["rails"]:
                np.testing.assert_allclose(rails["terminal"], predicted, rtol=1e-12)

    report = dict(scope="Two independently programmed dense real stages with signed-real inputs. The two "
                  "seeds use different matrix pairs. Within each seed the held weights, input vectors, "
                  "calibration and noise realizations match. SFG weights cold-filled at calls 0,24,48,72. "
                  "Only the DFG cold-fill interval changes. The amplifier and signal/idler memories persist "
                  "through all 96 calls. Costs include modeled pump source and incremental native amplifier "
                  "energy. Native-mode output projection, 4x conversion and all original omissions apply.",
                  parent="tight-003.json", measurements=records)
    (HERE / "readout-lifetime.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
