"""Measure coherent input leakage with all matrix weights zero and gain pumps on."""
import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from complex_mvm import Port, complex_normal
from system_run import Design, Simulation, propagate


def measure(design, workers):
    port = Port(design.size, design.width, spacing_ghz=design.pitch_ghz,
                phase_reference=design.phase_reference)
    sim = Simulation(seed=636281, workers=workers, calls=2, stages=1, nodes=12, noise=False)
    x = complex_normal(np.random.default_rng(sim.seed), design.size)
    batch = np.stack([x, 1j*x])
    zeros = np.zeros((design.size, design.size), complex)
    readings = []
    for alternate, extinction in ((False, 20), (False, 30), (False, 40), (True, 20)):
        point = replace(design, alternate_bands=alternate, mode_extinction_db=extinction)
        receipt, combs, _ = propagate([zeros], batch, point, sim)
        output = port.decode(combs)
        signal = np.linalg.norm(output)/np.linalg.norm(batch)
        leakage = np.linalg.norm((output[0]-1j*output[1])/2)/np.linalg.norm(x)
        readings.append(dict(alternate_bands=alternate,effective_extinction_db=extinction,
                             rms_output_per_unit_input=float(signal),linear_leakage_per_unit_input=float(leakage),
                             matrix_pump_cold_pj=receipt['stages'][0]['matrix_cold_pj']))
    return dict(design=asdict(design),simulation=asdict(sim),readings=readings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    raw = json.loads(args.design.read_text())
    design = Design(**raw.get('design',raw))
    if not design.conjugate_output:
        parser.error('Supply a conjugated-output design.')
    print(json.dumps(measure(design,args.workers),indent=2))
