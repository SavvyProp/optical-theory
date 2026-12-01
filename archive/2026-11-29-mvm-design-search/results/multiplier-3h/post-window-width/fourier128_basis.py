"""Check the weak Fourier SFG compiler and native DFG output on every basis input."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "semantic" / "sfg"))
from ordinary_diagonals import flow, layout
from physical_terminal import Terminal
from serial_terminal import design


def check_matrix(rng, complex_weights, branches, width=128, dfg_visits=2):
    visits = width // branches
    oversampling = 12
    weights = rng.normal(size=(width, width))
    if complex_weights:
        weights = weights + 1j * rng.normal(size=weights.shape)
    weights /= np.linalg.norm(weights, axis=1, keepdims=True)

    probes = rng.normal(size=(4, width)) + 1j * rng.normal(size=(4, width))
    inputs = np.concatenate([np.eye(width), probes, 1j * probes])
    expected = inputs @ weights.T

    # The terminal uses one fixed pump tone, 0.25 dB inter-pass
    # field-path loss, and 0.3 dB inter-pass pump loss. Its target power transfer
    # is 65%. The compiler compensates that known scalar; no gain is fit to data.
    angles, response = design(1, 0.65, dfg_visits, 0.25, 0.08, 0.25, 0.3, groups=1)
    programs = layout(weights, branches, 1, response[0] ** 2, 1.0)
    expected_ends = list(range(visits - 1, width, visits))
    assert [ends[0] for _, ends in programs] == expected_ends
    assert all(masks.shape == (visits, 2 * width - 1) for masks, _ in programs)
    _, _, _, selected_bands = flow(
        programs, inputs, response[0] ** 2, 1.0, np.ones(1),
        1.0, "weak", guard=False, up=oversampling, collect_raw=True,
    )
    terminal = Terminal(width, angles, dfg_visits, 1.0, len(inputs), oversampling)
    native = terminal.apply(selected_bands, model="rotation")
    np.testing.assert_allclose(native, expected, atol=1e-10, rtol=1e-10)
    phase_rotated = native[width + len(probes):]
    direct = native[width:width + len(probes)]
    return {
        "weights": "complex" if complex_weights else "signed real",
        "basis_max_absolute_field_error": float(np.max(np.abs(native[:width] - expected[:width]))),
        "basis_relative_field_error": float(np.linalg.norm(native[:width] - expected[:width]) /
                                            np.linalg.norm(expected[:width])),
        "complex_probe_relative_field_error": float(np.linalg.norm(direct - expected[width:width + len(probes)]) /
                                                    np.linalg.norm(expected[width:width + len(probes)])),
        "i_times_input_max_absolute_field_error": float(np.max(np.abs(phase_rotated - 1j * direct))),
        "terminal_field_transfer": float(response[0]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(64, 128), default=128)
    parser.add_argument("--branches", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--dfg-visits", type=int, choices=(2, 4), default=2)
    args = parser.parse_args()
    seed = 4191
    random = np.random.default_rng(seed)
    report = {
        "width": args.width,
        "sfg_branches": args.branches,
        "sfg_visits_per_branch": args.width // args.branches,
        "pump_teeth_per_mask": 2 * args.width - 1,
        "useful_idler_bins_in_uncentered_index": [args.width - 1, 2 * (args.width - 1)],
        "dfg_visits": args.dfg_visits,
        "seed": seed,
        "basis_inputs_per_matrix": args.width,
        "complex_probes_per_matrix": 4,
        "phase_check": "Multiply each complex probe by i; every native output must also multiply by i.",
        "scope": ("Periodic-envelope weak SFG propagation with compiled loss pre-emphasis and branch phase "
                  f"registration, central-band extraction, and {('two' if args.dfg_visits == 2 else 'four')} "
                  "undepleted DFG rotations on the native "
                  "comb. Calibrated scalar transfer only. Excludes loaded gain, finite-window routing, "
                  "pump depletion and noise; no energy or cascade claim."),
        "results": [check_matrix(random, complex_weights, args.branches, args.width, args.dfg_visits)
                    for complex_weights in (False, True)],
    }
    print(json.dumps(report, indent=2, allow_nan=False))
