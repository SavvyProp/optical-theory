"""Check the ideal Fourier–Hankel map and the existing geometry model at larger widths."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / "results" / "spatial-awgr-4h" / "parametric"
sys.path.insert(0, str(MODELS))
from stationary_edge import OPA, native_basis, pair_code, setup
from stationary_opa import audit
from bank_geometry import schedule


def verify_matrix(rail_widths, teeth, pitch, edge_ps, radix=2):
    """Compile a dense random real W, then reconstruct each column from physical pump sums."""
    capacity = max(rail_widths)
    pairs = pair_code(teeth, "flat")
    port = SimpleNamespace(k=teeth, T=1000 / pitch, hermitian=True, logical_to_teeth=pairs)
    basis, _ = native_basis(port, capacity, edge_ps, "raised-cosine-4")
    code = pairs @ basis
    rng = np.random.default_rng(1024288)
    width = sum(rail_widths)
    output_bins = np.arange(teeth)[:, None]
    pump_bins = np.arange(2 * teeth - 1)[:, None]
    if teeth % radix:
        raise ValueError("Equal router groups require a whole number of teeth per guide.")
    visits = np.arange(teeth // radix)
    error_power = target_power = exterior_max = 0.
    for out_width in rail_widths:
        out_code = code[:, :out_width]
        for in_width in rail_widths:
            in_code = code[:, :in_width]
            block = rng.normal(size=(out_width, in_width)) / np.sqrt(width)
            target = out_code @ block @ in_code.T
            wave_map = np.zeros_like(target)
            for residue in range(radix):
                inputs = np.arange(residue, teeth, radix)
                idlers = pump_bins - inputs
                valid = (idlers >= 0) & (idlers < teeth)
                coefficients = np.where(valid, target[idlers.clip(0, teeth - 1), inputs], 0.)
                masks = np.fft.fft(coefficients, axis=1) / len(visits)
                masks *= np.exp(-2j * np.pi * residue * visits / teeth)
                phase = np.exp(2j * np.pi * np.outer(visits, inputs) / teeth)
                recovered = masks @ phase
                wave_map[:, inputs] = recovered[output_bins + inputs, np.arange(len(inputs))]
                exterior_max = max(exterior_max, float(np.max(np.abs(recovered[~valid]))))
            ideal = out_code @ block
            error_power += np.linalg.norm(wave_map @ in_code.conj() - ideal) ** 2
            target_power += np.linalg.norm(ideal) ** 2
    error = float(np.sqrt(error_power / target_power))
    if max(error, exterior_max) >= 1.e-10:
        raise ValueError("The reconstructed ideal map exceeded numerical tolerance.")
    return dict(independent_input_columns=width, independent_real_weights=width**2,
                relative_all_column_field_error=error, largest_exterior_coefficient=exterior_max)


def evaluate(rail_widths, teeth, pitch, frozen, radix=2, clear_slots=1):
    rails = len(rail_widths)
    clock = 4000 / pitch
    _, geo = setup(rails, radix, teeth, radix, pitch, "locked", clock=clock, opts=frozen["opts"])
    visits = geo["visits_per_guide"]
    frames = [schedule(1, radix, 1, pitch, clock, streams, clear=clear_slots,
                       native_F=teeth, visits=visits, final_return=True) for streams in range(1, 9)]
    frame = min((f for f in frames if f["schedule_ok"] and f["uniform_starts"]),
                key=lambda f: f["issue_ps"])
    geo.update(frame)
    layout = audit(geo, OPA(**frozen["o"]), None)
    pump_bins = 2 * teeth - 1 + 2 * frozen["opts"]["fit_guard"]
    span = (pump_bins - 1) * pitch / 1000
    if span > 6.5 or pump_bins > 516:
        raise ValueError("Outside the campaign weight-source envelope.")
    return dict(native_width=sum(rail_widths), coordinates_per_rail=rail_widths, native_teeth_per_rail=teeth,
                pitch_GHz=pitch, pump_addresses_per_guide=pump_bins, pump_span_THz=span,
                guides=geo["physical_guides"], output_gain_guides=rails, visits=geo["visits_per_guide"],
                local_sorter_radix=radix, fields_per_output_combiner=radix*rails, lap_ps=clock,
                clear_slots_per_frame=clear_slots, minimum_signal_guard_ps=frame["minimum_signal_guard_ps"],
                interleaved_packets=geo["streams"], issue_ps=geo["issue_ps"],
                timing_only_real_TOPS=2*sum(rail_widths)**2/geo["issue_ps"],
                estimated_occupied_mm2=layout["occupied_optical_mm2"],
                ideal_field_check=verify_matrix(rail_widths, teeth, pitch, frozen["edge"], radix))


if __name__ == "__main__":
    frozen = json.loads((MODELS / "size-refine-96-fixed.json").read_text())
    settings = [([96]*3, 100, 25), ([128]*8, 132, 24), ([116]*8+[96], 120, 25),
                ([96]*10+[64], 100, 25)]
    result = dict(scope="Ideal linear, conjugating DFG with aligned, lossless ports. Timing and area use the frozen 288 optical restoration hardware and optimistic routing model. Loaded gain, matrix energy, noise and physical precision at 1024 are untested.",
                  settings=[evaluate(*cfg, frozen) for cfg in settings],
                  matched_1024_sorter_comparison=[
                      evaluate([128]*8, 132, 24, frozen, radix=radix, clear_slots=clear_slots)
                      for radix, clear_slots in [(2, 1), (3, 1), (4, 1), (4, 2)]])
    (HERE / "scale-to-1024.json").write_text(json.dumps(result, indent=2) + "\n")
