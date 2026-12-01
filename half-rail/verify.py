"""Check both complex derivatives and every address of the retained 1024-port design."""
import argparse
import json
from pathlib import Path

import numpy as np

from training import Port, RowMultiplier, backward, read, resident_backward, sfg_write
from complex_mvm import complex_normal


def relative(value, target):
    return float(np.linalg.norm(value-target) / max(np.linalg.norm(target), 1e-30))


def audit():
    port = Port(1024)
    lanes = 64
    rng = np.random.default_rng(91231)
    n = port.size
    matrix = complex_normal(rng, (n, n)) / np.sqrt(n)
    x, target, dx = complex_normal(rng, (3, n))
    da = complex_normal(rng, (n, n)) / np.sqrt(n)
    y = read(matrix, x, port, lanes)
    g = y - target
    gx = backward(matrix, g, port, lanes)
    ga = np.outer(g, x).conj()
    inner = lambda a, b: float(np.vdot(a, b).real)
    def loss(a, u):
        residual = read(a, u, port, lanes) - target
        return inner(residual, residual) / 2

    eps = 1.e-4
    fd_x = (loss(matrix, x+eps*dx)-loss(matrix, x-eps*dx)) / (2*eps)
    fd_a = (loss(matrix+eps*da, x)-loss(matrix-eps*da, x)) / (2*eps)
    # A physical perturbation dP corresponds to conj(dP) in the logical matrix.
    dp = 1j*da
    fd_p = (loss(matrix+eps*dp.conj(), x)-loss(matrix-eps*dp.conj(), x)) / (2*eps)
    reader = RowMultiplier(matrix, port, lanes, conjugate_output=True)
    adjoint = RowMultiplier(matrix.T, port, lanes, conjugate_output=True)
    basis_error = {"forward": 0., "backward": 0.}
    for start in range(0, n, 32):
        columns = np.arange(start, start+32)
        probes = np.zeros((len(columns), n), complex)
        probes[np.arange(len(columns)), columns] = 1.
        for phase in (1., 1j):
            encoded = port.encode(phase * probes)
            for name, circuit, expected in (
                    ("forward", reader, matrix[:, columns].T),
                    ("backward", adjoint, matrix[columns])):
                measured = port.decode(circuit.propagate(encoded))
                bound = float(np.max(np.abs(measured-(phase*expected).conj())))
                basis_error[name] = max(basis_error[name], bound)

    rate = 0.25/inner(x, x)
    serial = sfg_write(matrix, x, g, rate, port, lanes)
    grouped = sfg_write(matrix, x, g, rate, port, lanes, parallel_rows=8)
    parallel = sfg_write(matrix, x, g, rate, port, lanes, parallel_rows=lanes)
    pump_increment = (matrix.conj()-serial)/rate
    fraction = loss(serial.conj(), x)/loss(matrix, x)
    adjoint_left = inner(g, read(matrix, dx, port, lanes))
    adjoint_right = inner(gx, dx)
    addresses = [reader.schedule(step)[1] for step in range(reader.steps)]
    assert np.array_equal(np.sort(np.concatenate(addresses)), np.arange(n))
    comparisons = {
        "forward_relative": relative(y, (matrix @ x).conj()),
        "adjoint_relative": relative(gx, (matrix.T @ g).conj()),
        "original_pump_adjoint_relative": relative(resident_backward(matrix, g, port, lanes), (matrix.T @ g).conj()),
        "real_adjoint_identity": relative(adjoint_left, adjoint_right),
        "central_difference_input": relative(fd_x, inner(gx, dx)),
        "central_difference_logical_weights": relative(fd_a, inner(ga, da)),
        "central_difference_pump_weights": relative(fd_p, inner(ga.conj(), dp)),
        "sfg_increment_relative": relative(pump_increment, np.outer(g, x)),
        "serial_vs_grouped_increment": float(np.linalg.norm(grouped-serial)/np.linalg.norm(rate*pump_increment)),
        "serial_vs_parallel_increment": float(np.linalg.norm(parallel-serial)/np.linalg.norm(rate*pump_increment)),
    }
    assert max(comparisons.values()) < 1.e-7, comparisons
    assert max(basis_error.values()) < 1.e-12 and abs(fraction-0.75**2) < 1e-10
    return {"seed": 91231, "size": n, "rows_per_step": lanes, "steps_per_read": reader.steps,
            "active_weights_checked": n*n, "basis_peak_absolute_error": basis_error,
            "basis_input_phases": ["1","i"], "errors": comparisons,
            "one_example_loss_after_over_before": fraction,
            "write_slots_8_guides": lanes*reader.steps, "write_slots_512_guides": reader.steps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(), indent=2) + "\n"
    if args.out:
        args.out.write_text(result)
    print(result, end="")
