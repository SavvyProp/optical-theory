"""Check the eight dedicated output banks against the existing 1024 shared-output design."""
import json
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parent))
from complex_mvm import Port, RowMultiplier, complex_normal
from routing_complex import eight_residues, output_clock


def apply_banks(matrix, inputs, port, total_paths):
    paths = total_paths // port.rails
    compiler = RowMultiplier(matrix, port, paths, conjugate_output=True)
    signal = port.encode(inputs)[..., port.active]
    out = np.zeros((len(inputs), port.rails, port.slots), dtype=complex)
    visited = np.zeros((port.rails, port.teeth), dtype=int)
    pump_bins = [[set() for _ in range(paths)] for _ in range(port.rails)]

    for slot in range(compiler.fold):
        for bank in range(port.rails):
            # Each bank draws one packet at the same time. The archive stores
            # these same per-bank row programs consecutively in its compiler.
            packet = bank * compiler.fold + slot
            dest, rows, carriers = compiler.schedule(packet)
            local_teeth = np.arange(paths) * compiler.fold + slot
            np.testing.assert_array_equal(rows, bank * port.teeth + local_teeth)
            np.testing.assert_array_equal(carriers, port.active[local_teeth])
            assert dest == bank
            visited[bank, local_teeth] += 1
            for lane, (row, carrier) in enumerate(zip(rows, carriers)):
                for rail in range(port.rails):
                    frequencies, weights = compiler.pump_packet(packet, lane, rail)
                    np.testing.assert_array_equal(frequencies, port.active + carrier)
                    pump_bins[bank][lane].update(frequencies)
                    cols = slice(rail * port.teeth, (rail + 1) * port.teeth)
                    np.testing.assert_array_equal(weights, matrix[row, cols].conj())
                    out[:, bank, carrier] += signal[:, rail].conj() @ weights

    np.testing.assert_array_equal(visited, np.ones_like(visited))
    assert all(len(bins) == port.teeth + compiler.fold - 1 for bank in pump_bins for bins in bank)
    return port.decode(out)


def check():
    receipt = json.loads((STUDY / 'validation/split-gain-1024.json').read_text())
    d = receipt['design']
    r = receipt['stages'][0]['resources']
    port = Port(d['size'], d['width'], spacing_ghz=d['pitch_ghz'])
    paths = d['rows'] // port.rails
    slots = port.teeth // paths
    rng = np.random.default_rng(631822)
    a, b = [complex_normal(rng, (port.size, port.size)) / np.sqrt(port.size) for _ in range(2)]
    x = complex_normal(rng, (4, port.size))
    y = apply_banks(a, x, port, d['rows'])
    z = apply_banks(b.conj(), y, port, d['rows'])
    targets = [(y, (x @ a.T).conj()), (z, (x @ a.T) @ b.T)]
    errors = [float(np.linalg.norm(v - ref) / np.linalg.norm(ref)) for v, ref in targets]
    assert max(errors) < 1e-12

    # Only the existing destination switch is removed by the spatial assignment.
    tree_pj = output_clock(port.rails, 1, r['slot_ps'], r['issue_ns'] * 1000,
                           d['gate_mm'], d['gate_width'], tree_only=True, word=port.word_ps)[2]
    local = eight_residues(paths, d['hold'], r['taps'])
    collector_couplers = int(local['row_collector_couplers']) + 2 * (slots - 1)
    output_gain_guides = port.rails * r['output_gain_guides']
    return dict(output_rails=port.rails, row_paths_per_rail=paths, slots_per_vector=slots,
                matrix_guides=paths * port.rails**2, input_gain_guides=port.rails * d['front_groups'],
                local_output_gain_guides=output_gain_guides, pump_teeth_per_packet=port.teeth,
                distinct_pump_teeth_per_guide=port.teeth + slots - 1,
                longest_local_alignment_ps=(slots - 1) * r['slot_ps'],
                archived_central_switch_fj_per_complex_mac=1000 * tree_pj / port.size**2,
                archived_collector_couplers=r['collector_couplers'],
                copied_folded_collector_couplers_per_rail=collector_couplers,
                copied_folded_collector_couplers_total=collector_couplers * port.rails,
                ideal_one_stage_relative_error=errors[0], ideal_two_stage_relative_error=errors[1])


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))
