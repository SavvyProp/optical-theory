"""Share a fixed-frequency DFG bus across adjacent encoded output rows in time."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY))
from basis import D, F, N, PORT, RAILS, weight


def basis_errors(rows_per_bus, seed):
    """Propagate all basis columns through two ideal encoded matrices and remappers."""
    fixed_teeth = np.arange(0, F, rows_per_bus)
    truth = np.eye(N)
    fields = PORT @ truth.reshape(RAILS, D, N)
    errors = []
    for stage in range(2):
        matrix = weight(seed, stage, None)
        tiles = matrix.reshape(RAILS, D, RAILS, D).transpose(0, 2, 1, 3)
        masks = (PORT @ tiles) @ PORT.T
        output = np.zeros_like(fields)
        conjugated_inputs = fields.conj()
        for dest in range(RAILS):
            for offset in range(rows_per_bus):
                # One fixed carrier per bus. Only the pump coefficients change
                # to select the desired encoded row on this pass.
                partials = masks[dest][:, fixed_teeth + offset, :] @ conjugated_inputs
                sparse = np.zeros((F, N), dtype=complex)
                sparse[fixed_teeth] = partials.sum(axis=0)
                # Ideal coherent shift of the entire sparse comb and ideal
                # alignment with the other subslots of this destination rail.
                output[dest] += np.roll(sparse, offset, axis=0)
        fields = output
        truth = matrix @ truth
        wanted = PORT @ truth.reshape(RAILS, D, N)
        errors.append(float(np.linalg.norm(fields - wanted) / np.linalg.norm(wanted)))
    if max(errors) > 1e-10 or max(fixed_teeth) + rows_per_bus > F:
        raise ValueError("Output rows failed native optical reconstruction.")
    return errors


def interleaver_aperture(rows_per_bus, word_ps):
    # A lossless Fourier interleaver with R delay paths separated by T/R
    # has unit transfer at the assigned tooth centers. Finite rectangular
    # subcomb envelopes see all paths together over only part of the burst.
    # Sample in units of T/R, half-way between edges, to avoid endpoint rules.
    delays = np.arange(rows_per_bus)
    times = np.arange(2 * rows_per_bus - 1) + 0.5
    ages = times[:, None] - delays
    overlap = ((ages >= 0) & (ages < rows_per_bus)).mean(axis=1)
    delay_span = (rows_per_bus - 1) * word_ps / rows_per_bus
    return dict(plateau_ps_for_one_word_subcombs=float(np.count_nonzero(overlap == 1) * word_ps / rows_per_bus),
                flat_subcomb_ps_needed_for_one_word_plateau=word_ps + delay_span)


def main():
    record = json.loads((STUDY / "qualification/901-two-word-independent.json").read_text())
    settings = record["settings"]
    word_ps = 1000 / 24
    result = []
    for rows_per_bus in (1, 2, 3, 4):
        assert F % rows_per_bus == 0
        buses = F // rows_per_bus
        sections = buses * RAILS
        slots = RAILS * rows_per_bus
        result.append(dict(
            output_rows_per_bus=rows_per_bus, buses=buses, matrix_weight_loops=sections,
            stored_masks_per_loop=slots, total_masks=slots * sections,
            pump_interfaces_including_16_amplifiers=2 * (sections + 16),
            slots_per_vector=slots, destination_train_ns=slots * settings["slot_ps"] / 1000,
            shifts_GHz=[24 * offset for offset in range(rows_per_bus)],
            ideal_cascade_relative_field_errors=basis_errors(rows_per_bus, record["seed"]),
            ideal_delay_interleaver=interleaver_aperture(rows_per_bus, word_ps),
        ))
    print(json.dumps(dict(basis_columns=N, seed=record["seed"], rows=result), indent=2))


if __name__ == "__main__":
    main()
