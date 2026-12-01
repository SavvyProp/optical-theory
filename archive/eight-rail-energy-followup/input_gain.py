"""Evaluate eight phase-sensitive input amplifiers ahead of the existing rail fan-outs.

Run from the project root. The historical symmetric-noise forward solver still
performs the full two-matrix optical cascade and bills matrix and row pumps.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--input-db", type=float, required=True)
parser.add_argument("--input-mm", type=float, required=True)
parser.add_argument("--length", type=float, default=.75, help="Matrix-guide length in mm.")
parser.add_argument("--rf", type=float, default=3)
parser.add_argument("--rf-group", type=int, default=2)
parser.add_argument("--row-mm", type=float, default=5)
parser.add_argument("--row-db", type=float, default=45)
parser.add_argument("--group-loss-db", type=float, default=0, help="Extra insertion on each native return and its release.")
parser.add_argument("--weight-return-db", type=float, default=1.08)
parser.add_argument("--weight-feedback", type=float, default=.84)
parser.add_argument("--brightness", type=int, default=360000)
parser.add_argument("--mask-db", type=float, default=.36)
parser.add_argument("--seed", type=int, default=1243919, dest="seed")
parser.add_argument("--calls", type=int, default=6)
parser.add_argument("--challenge", choices=("dense","focus"), default="dense")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
root = Path.cwd()
archive = root / "archive/2026-11-29-mvm-design-search"
sys.path.insert(0, str(archive / "results/tile-scaling-1k-2k/eight-rail-split/training-evaluation"))
import type_ii_read as tile
from restorer import UnfilteredPump
from packet import HPJ

reference_run = tile.wave.run
stages = []

def with_input_gain(options):
    original = tile.wave.RestoredBank

    class InputAmplifiedBank(original):
        def __init__(self, config, weights, device, **kwargs):
            gain = 10 ** (args.input_db / 10)
            config = dict(config, return_db=args.weight_return_db, u_ret=args.weight_feedback)
            for key in ("lap_db", "idler_db", "last_signal_return_db", "last_idler_return_db"):
                config[key] += args.group_loss_db
            super().__init__(config, weights / np.sqrt(gain), device, **kwargs)
            self.stage = len(stages)
            self.input_rng = np.random.default_rng(device + 83321)
            input_settings = replace(self.gain_cell.c, gain_db=args.input_db, cap_db=args.input_db, trim_db=0)
            # Scale the fixed top-up for the expected additional photons on a
            # bright native input. The returned pump itself is propagated.
            input_opa = replace(self.gain_cell.o, length_mm=args.input_mm,
                                fit_depletion=(gain - 1) * options.n / (options.rails * options.teeth),
                                pump_excess_db=0)
            self.front = UnfilteredPump(input_settings, device + 15677, opa=input_opa)
            self.front.out_filter = np.ones_like(self.front.out_filter)
            self.account = {"input_pump_wall_pj": [], "input_field_gain_db": [],
                            "mean_pj_per_rail": [],
                            "input_peak_pump_w": self.front.r**2/(self.front.slope_opa*self.front.T)}
            stages.append(self.account)

        def flow(self, x, returned, predicted, rng, training=False):
            if args.input_db == 0:
                return super().flow(x, returned, predicted, rng, training)
            if training:
                incident = np.full(x.shape[:-1], self.front.r, dtype=complex)
                amplified, _, _ = self.front.march(x, incident, self.input_rng, False)
            else:
                # The first external port receives a coherent state. Stage two
                # already receives the noisy emitted waveform from stage one.
                if self.stage == 0:
                    noise = self.input_rng.standard_normal(x.shape) + 1j*self.input_rng.standard_normal(x.shape)
                    incident_signal = x + np.sqrt(self.FS / (4*self.bright)) * noise
                else:
                    incident_signal = x
                amplified, clean, _, cost, _ = self.front.amplify(incident_signal, None, self.input_rng)
                projected = abs(np.vdot(x, clean)) / np.vdot(x, x).real
                self.account["input_field_gain_db"].append(float(20*np.log10(projected)))
                self.account["input_pump_wall_pj"].append(float(cost))
                low_scale = self.bright * HPJ / self.FS
                ledger = self.front.ledger[-1]
                self.account["mean_pj_per_rail"].append({
                    "signal_in": float(np.mean(np.sum(abs(incident_signal)**2, axis=-1)) * low_scale),
                    "signal_out": float(np.mean(np.sum(abs(amplified)**2, axis=-1)) * low_scale),
                    "pump_in": ledger["incident_optical_pj_per_rail"],
                    "pump_out": ledger["all_return_optical_pj_per_rail"],
                })
            return super().flow(amplified, returned, predicted, rng, training)

        def amplifier(self, raw, state, rng):
            field, clean, recovered, row_cost, ase, spill = super().amplifier(raw, state, rng)
            # RestoredBank.amplifier returns spill as the sixth item. Both pump
            # costs enter the same per-read restoration ledger; retain its spill.
            return field, clean, recovered, row_cost + (self.account["input_pump_wall_pj"][-1] if args.input_db else 0), ase, spill

    with patch.object(tile.wave, "RestoredBank", InputAmplifiedBank):
        return reference_run(options)

base_script = root / "archive/eight-rail-forward-energy/soa_replay.py"
sys.argv = [str(base_script), "--rf", str(args.rf), "--grp", str(args.rf_group),
            "--opalen", str(args.row_mm), "--outgain", str(args.row_db), "--cap", str(args.row_db),
            "--bright", str(args.brightness), "--mask", str(args.mask_db),
            "--seed", str(args.seed), "--calls", str(args.calls), "--challenge", args.challenge,
            "--length", str(args.length), "--sg", "0", "--ig", "0", "--bias", "0",
            "--wigner", "--out", str(args.out)]
with patch.object(tile.wave, "run", with_input_gain):
    runpy.run_path(str(base_script), run_name="__main__")
result = json.loads(args.out.read_text())
result["input_gain_settings"] = {k:v for k,v in vars(args).items() if k != "out"}
result["input_gain_diagnostics"] = stages
args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
