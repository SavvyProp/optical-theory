"""Replay the reader, its transposed program or a recalibrated rank-one write."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
from training import Port, sfg_write
from complex_mvm import complex_normal
from optical_model import Design, Simulation, propagate, run, save


def settings():
    return Design(**json.loads((HERE / "design.json").read_text()))


def simulate_backward(design, sim):
    # Match the first forward matrix from run(). The independent upstream
    # derivative is a valid real linear loss Re(g^H y) for each example.
    matrix = complex_normal(np.random.default_rng(sim.seed), (design.size, design.size)) / np.sqrt(design.size)
    errors = complex_normal(np.random.default_rng(1009 + sim.seed), (sim.calls, design.size))
    receipt, combs, _ = propagate(matrix.T, errors, design, replace(sim, challenge="supplied", input_pattern="supplied"))
    port = Port(design.size, design.width, spacing_ghz=design.pitch_ghz, phase_reference=design.phase_reference)
    observed = port.decode(combs)
    reference = (errors @ matrix).conj()
    cosine = np.sum((observed.conj() * reference).real, axis=1) / (
        np.linalg.norm(observed, axis=1) * np.linalg.norm(reference, axis=1))
    receipt["backward_check"] = {
        "program": "transpose of forward matrix 0",
        "upstream_gradient_seed": 1009 + sim.seed,
        "coordinate_real_cosines": cosine.tolist(),
        "relative_coordinate_rms": float(np.linalg.norm(observed-reference)/np.linalg.norm(reference)),
    }
    return receipt


def simulate_recompiled_write(design, sim):
    matrix = complex_normal(np.random.default_rng(sim.seed), (design.size, design.size)) / np.sqrt(design.size)
    rng = np.random.default_rng(sim.seed+2099)
    probes = complex_normal(rng, (sim.calls, design.size))
    target = complex_normal(rng, design.size)
    port = Port(design.size, design.width, spacing_ghz=design.pitch_ghz, phase_reference=design.phase_reference)
    sim = replace(sim, challenge="supplied", input_pattern="supplied")
    before, combs, _ = propagate(matrix, probes, design, sim)
    original = port.decode(combs)
    x = probes[0]
    g = original[0] - target
    rate = .25/np.vdot(x, x).real
    new_pump = sfg_write(matrix, x, g, rate, port, design.rows)
    # Recompile both matrices through the same calibrated read hardware and use
    # identical noise seeds to isolate the differential response of the reader.
    after, combs, _ = propagate(new_pump.conj(), probes, design, sim)
    observed = port.decode(combs)
    change = observed-original
    intended = -rate*(probes.conj() @ x)[:, None]*g

    def differential(selected):
        ref, measured = intended[selected], change[selected]
        return {
            "relative_coordinate_rms": float(np.linalg.norm(measured-ref)/np.linalg.norm(ref)),
            "real_cosine": float(np.vdot(ref, measured).real/(np.linalg.norm(ref)*np.linalg.norm(measured))),
            "observed_to_expected_field_norm": float(np.linalg.norm(measured)/np.linalg.norm(ref)),
        }

    return {
        "design": before["design"], "simulation": before["simulation"],
        "input_and_target_seed": sim.seed+2099, "write_rate": float(rate),
        "method": "ideal addressed SFG increment, complete recompilation, common noise before and after",
        "training_probe": differential(0), "independent_probes": differential(slice(1,None)),
        "independent_expected_rms_over_training_change": float(
            np.linalg.norm(intended[1:])/(np.sqrt(len(probes)-1)*np.linalg.norm(intended[0]))),
        "loss_after_over_before": float((np.linalg.norm(observed[0]-target)/np.linalg.norm(g))**2),
        "ideal_loss_ratio_for_observed_error": .75**2,
        "read_before": before["stages"][0], "read_after": after["stages"][0],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cascade", "backward", "rewrite"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    sim = Simulation(seed=831735, calls=8, stages=2, nodes=16, iterations=5,
                     workers=args.workers, chunksize=8, full_period=True)
    replay, filename = {"cascade": (run, "forward-cascade.json"),
                        "backward": (simulate_backward, "backward.json"),
                        "rewrite": (simulate_recompiled_write, "recompiled-write.json")}[args.mode]
    receipt = replay(settings(), sim)
    output = args.out or HERE / "evidence" / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    save(output, receipt)
    print(output)
