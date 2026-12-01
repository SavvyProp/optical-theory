"""Check the conjugated native port independently of the finite-guide energy estimates."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from complex_mvm import Port, RowMultiplier, complex_normal


def check(size, rows, reference):
    rng = np.random.default_rng(size + rows + 8212)
    port = Port(size, phase_reference=reference)
    a, b = [complex_normal(rng, (size, size)) / np.sqrt(size) for _ in range(2)]
    first = RowMultiplier(a, port, rows, conjugate_output=True)
    second = RowMultiplier(b.conj(), port, rows, conjugate_output=True)
    largest_basis_error = 0.
    for start in range(0, size, 32):
        columns = np.arange(start, min(start + 32, size))
        basis = np.zeros((len(columns), size), dtype=complex)
        basis[np.arange(len(columns)), columns] = 1.
        for phase in (1., 1j):
            observed = port.decode(first.propagate(port.encode(phase * basis)))
            expected = (phase * a[:, columns].T).conj()
            largest_basis_error = max(largest_basis_error, float(np.max(abs(observed - expected))))

    x = complex_normal(rng, size)
    signal = port.encode(x)
    first_output = first.propagate(signal)
    y = port.decode(first_output)
    z = port.decode(second.propagate(first_output))
    one_error = float(np.linalg.norm(y - (a @ x).conj()) / np.linalg.norm(y))
    two_error = float(np.linalg.norm(z - b @ (a @ x)) / np.linalg.norm(z))

    # Mix every pump-signal pair on a selected physical row. Only its native
    # difference-frequency bin is passed by the ideal collector.
    largest_mixing_error = 0.
    bins = 4 * port.slots
    for step, lane in ((0, 0), (first.steps // 2, rows // 2), (first.steps - 1, rows - 1)):
        output_rail, logical_rows, carriers = first.schedule(step)
        carrier = carriers[lane]
        assert carrier == port.active[logical_rows[lane] % port.teeth]
        row_field = 0j
        for rail in range(port.rails):
            pump = np.zeros(bins, complex)
            addresses, values = first.pump_packet(step, lane, rail)
            assert len(np.unique(addresses)) == port.teeth
            pump[addresses] = values
            mixed = np.fft.ifft(pump) * np.fft.ifft(signal[rail], n=bins).conj()
            row_field += (np.fft.fft(mixed) * bins)[carrier]
        largest_mixing_error = max(largest_mixing_error, float(abs(row_field-first_output[output_rail, carrier])))
    assert max(largest_basis_error, largest_mixing_error, one_error, two_error) < 1e-12
    return dict(size=size, rows=rows, phase_reference=reference, maximum_basis_error=largest_basis_error,
                maximum_selected_frequency_error=largest_mixing_error, dense_relative_error=one_error,
                native_two_stage_relative_error=two_error)


if __name__ == '__main__':
    results = [check(n, rows, ref) for n in (512, 1024) for rows, ref in ((128, 'flat'), (32, 'chirp'))]
    print(json.dumps(results, indent=2))
