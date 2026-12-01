"""Complex read, adjoint read, and separately addressed sum-frequency write."""
from pathlib import Path
import sys

import numpy as np

STUDY = Path(__file__).resolve().parents[1] / "archive/2026-12-01-before-half-rail/results/complex-dot-3h"
sys.path.insert(1, str(STUDY))
from complex_mvm import Port, RowMultiplier


def read(matrix, vector, port, lanes):
    reader = RowMultiplier(matrix, port, lanes, conjugate_output=True)
    return port.decode(reader.propagate(port.encode(vector)))


def backward(matrix, error, port, lanes):
    """Real-inner-product adjoint, using the same row paths with transposed weights."""
    return read(np.asarray(matrix).T, error, port, lanes)


def resident_backward(matrix, error, port, lanes):
    """Ideal DFG with the original sum-frequency packets and a selected error tone.

    Accumulation takes place on the original signal teeth. The proposed receiver
    must retain their complex phases across row lanes and packet times.
    """
    if port.phase_reference != "flat":
        raise ValueError("This reverse port assumes the selected flat native phase reference.")
    error_combs = port.encode(error)
    if error_combs.ndim != 2:
        raise ValueError("Supply one upstream gradient per traversal of the schedule.")
    schedule = RowMultiplier(matrix, port, lanes, conjugate_output=True)
    accumulator = np.zeros_like(error_combs)
    for step in range(schedule.steps):
        output_rail, _, carriers = schedule.schedule(step)
        for lane, carrier in enumerate(carriers):
            tone = error_combs[output_rail, carrier]
            for rail in range(port.rails):
                high_bins, pump = schedule.pump_packet(step, lane, rail)
                accumulator[rail, high_bins-carrier] += pump * tone.conj()
    return port.decode(accumulator)


def sfg_write(matrix, vector, error, rate, port, lanes, parallel_rows=1):
    """Write one ideal SGD step to a copy of the pre-update pump memory.

    The result is in physical pump convention P = conj(A). Each writer uses the
    complete signal comb and a single error tooth on orthogonal polarizations.
    A group of parallel_rows lanes uses port.rails * parallel_rows SFG guides.
    """
    if port.phase_reference != "flat":
        raise ValueError("This writer is calibrated for the flat native phase reference.")
    if parallel_rows < 1 or lanes % parallel_rows:
        raise ValueError("Parallel write rows must divide the number of row paths.")
    signal = port.encode(vector)
    error_combs = port.encode(error)
    if signal.ndim != 2 or error_combs.ndim != 2:
        raise ValueError("Each write takes one saved forward vector and one upstream gradient.")
    schedule = RowMultiplier(matrix, port, lanes, conjugate_output=True)
    pump_memory = np.empty_like(schedule.matrix)
    # Hold one spatial bank on the writer for an entire circulation of packet slots.
    lanes_per_writer = lanes // parallel_rows
    for turn in range(lanes_per_writer):
        for step in range(schedule.steps):
            output_rail, rows, carriers = schedule.schedule(step)
            for writer in range(parallel_rows):
                lane = writer * lanes_per_writer + turn
                tone = np.zeros(port.slots, complex)
                carrier = carriers[lane]
                tone[carrier] = error_combs[output_rail, carrier]
                for rail, comb in enumerate(signal):
                    addresses, stored = schedule.pump_packet(step, lane, rail)
                    generated = np.convolve(tone, comb)  # Full, non-circular high band.
                    start = rail * port.teeth
                    pump_memory[rows[lane], start:start+port.teeth] = stored - rate * generated[addresses]
    return pump_memory
