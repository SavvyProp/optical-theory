"""Check native ports and the delivered matrix-pump budget for single-pass DFG row tiles."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent
TRAINING = ARCHIVE / "2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation"
sys.path.insert(0, str(TRAINING))
from write_model import native_encoder

RAILS, WIDTH, TEETH = 8, 128, 132
PITCH_THZ = .024
LENGTH_MM = 10.
SOURCE_READS = 96
RETURN_DB = 1.7
COUPLER_FIELD = .8
BRIGHTNESS = 500_000
INTERSECTION_LOSS_DB = .15
RESTORATION_DB = 40.


def mismatch(signal, output, material):
    ws, wi = (2 * np.pi * f for f in (signal, output))
    return ((material["ng_high"] - material["ng_signal"]) * ws
            + (material["ng_high"] - material["ng_idler"]) * wi) / .299792458 + .5e-6 * (
                material["beta2_high_ps2_km"] * (ws + wi)**2
                - material["beta2_signal_ps2_km"] * ws**2 - material["beta2_idler_ps2_km"] * wi**2)


def response(material, rows, length_mm=LENGTH_MM, bands=1):
    frequencies = (np.arange(TEETH) - (TEETH-1)/2) * PITCH_THZ
    row_groups = frequencies.reshape(-1, rows)
    column_centers = np.empty(TEETH)
    for residue in range(rows):
        for indices in np.array_split(np.arange(residue, TEETH, rows), bands):
            column_centers[indices] = frequencies[indices].mean()
    center = mismatch(column_centers[None, :],
                      np.repeat(row_groups.mean(axis=1), rows)[:, None], material)
    dk = mismatch(frequencies[None, :], frequencies[:, None], material) - center
    signal_loss, output_loss, pump_loss = [material[k] * np.log(10)/200 for k in
        ("native_signal_db_cm", "native_idler_db_cm", "high_db_cm")]
    z = length_mm * (1j*dk - signal_loss - pump_loss + output_loss)
    aperture = np.exp(-output_loss*length_mm) * np.expm1(z) / z
    slope = material["eta_norm_sfg_w_inv_cm2"] * (length_mm/10)**2 / (4/PITCH_THZ)
    return np.sqrt(slope) * aperture


def compile_block(target, transfer, rows):
    """Issue an independent pump spectrum per adjacent output group and input residue."""
    field = np.empty_like(target)
    pjs = 0.
    addresses = np.arange(rows)[:, None] + np.arange(0, TEETH, rows)[None, :]
    if len(np.unique(addresses)) != TEETH:
        raise ValueError("Two programmed weights share a pump tooth.")
    groups = TEETH // rows
    for residue in range(rows):
        weights = target[:, residue::rows].reshape(groups, rows, -1)
        h = transfer[:, residue::rows].reshape(weights.shape)
        pumps = np.empty((groups, TEETH), dtype=complex)
        # Each physical window starts at the group's first output plus the residue.
        pumps[:, addresses] = weights/h
        pjs += np.vdot(pumps, pumps).real
        field[:, residue::rows] = (h * pumps[:, addresses]).reshape(TEETH, -1)
    return field, pjs


def evaluate(rows, card):
    n = RAILS * WIDTH
    u = native_encoder()
    h = response(card, rows)
    rng = np.random.default_rng(83099)
    inputs = rng.normal(size=(n, 6))
    light = np.stack([u @ x for x in inputs.reshape(RAILS, WIDTH, -1)])
    branch_fanout = RAILS * TEETH // rows
    output_fanin = RAILS * rows
    # Pump-field amplitude retained between uses before the fixed refill coupler.
    residual = 10**(-(RETURN_DB + card["high_db_cm"] * LENGTH_MM/10)/20)
    cold = 1/(1-COUPLER_FIELD**2)
    warm = (1-COUPLER_FIELD*residual)**2 * cold
    fill_fraction = (cold + (SOURCE_READS-1)*warm) / SOURCE_READS
    stages = []
    for _ in range(2):
        w = rng.normal(size=(n, n))
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        out = np.zeros_like(light)
        basis_error, total_pj = 0., 0.
        # An idler bus receives one contribution from each of the eight rails.
        # B residue buses per selected row are combined by a final B:1 star.
        bus_pj = 0.
        bus_field = np.zeros_like(light)
        through_db = card["native_idler_db_cm"] * LENGTH_MM/10 + INTERSECTION_LOSS_DB
        for a in range(RAILS):
            for b in range(RAILS):
                block = w[a*WIDTH:(a+1)*WIDTH, b*WIDTH:(b+1)*WIDTH]
                expected = u @ block
                physical, pjs = compile_block(expected @ u.T, h, rows)
                basis_error = max(basis_error, float(np.max(np.abs(physical @ u.conj() - expected))))
                out[a] += physical @ light[b].conj()
                total_pj += pjs
                through = 10**(-through_db/20)
                remaining_sections = RAILS-1-b
                programmed = expected @ u.T / through**remaining_sections
                recovered, bus_block_pj = compile_block(programmed, h, rows)
                bus_pj += bus_block_pj
                # Pass the existing idler through the next section and then add
                # its local generated field, neglecting seeded parametric gain.
                bus_field[a] = through*bus_field[a] + recovered @ light[b].conj()
        bus_error = float(np.linalg.norm(bus_field-out)/np.linalg.norm(out))
        if bus_error > 1e-10:
            raise ValueError("Serial optical sums differ from the parallel sums.")
        light = out
        inputs = w @ inputs
        ideal = np.stack([u @ x for x in inputs.reshape(RAILS, WIDTH, -1)])
        cascade_error = float(np.linalg.norm(light-ideal)/np.linalg.norm(ideal))
        if max(basis_error, cascade_error) > 1e-10:
            raise ValueError("Physical field failed to return the encoded target.")
        stages.append(dict(max_logical_basis_field_error=basis_error,
            serial_collection_relative_error=bus_error,
            serial_guided_weight_pump_fj_per_mac_at_unit_scale=1000*bus_pj/n**2,
            cumulative_relative_field_error_six_vectors=cascade_error,
            guided_weight_pump_fj_per_mac_at_unit_coefficient_scale=1000*total_pj/n**2))
    guided = np.mean([s["guided_weight_pump_fj_per_mac_at_unit_coefficient_scale"] for s in stages])
    budget = []
    for scale in (.5, 1.):
        power = scale**2/(branch_fanout*output_fanin)
        budget.append(dict(coefficient_field_scale=scale,
            mean_supplied_weight_pump_fj_per_mac=guided*scale**2*fill_fraction,
            required_ideal_output_gain_db=-10*np.log10(power),
            relative_one_quadrature_vacuum_rms_at_unit_output=1/(2*np.sqrt(BRIGHTNESS*power))))
    alpha2 = 10**(-RESTORATION_DB/10)
    guided_bus = np.mean([s["serial_guided_weight_pump_fj_per_mac_at_unit_scale"] for s in stages])
    matched = {}
    for name, coefficient, fanin in (("parallel_star", guided, output_fanin),
                                     ("eight_section_bus", guided_bus, rows)):
        scale2 = alpha2 * branch_fanout * fanin
        matched[name] = dict(output_restoration_power_gain_db=RESTORATION_DB,
                coefficient_field_scale=np.sqrt(scale2),
                supplied_weight_pump_fj_per_mac=fill_fraction*coefficient*scale2)
    return dict(rows=rows, columns=TEETH//rows, projections_per_mvm=RAILS**2*TEETH,
                matched_restoration=matched,
                ideal_one_quadrature_vacuum_relative_rms=1/(2*np.sqrt(BRIGHTNESS*alpha2)),
                interstage_passive_insertion_db=INTERSECTION_LOSS_DB,
                additional_full_guide_idler_loss_db=card["native_idler_db_cm"]*LENGTH_MM/10,
                active_pump_teeth_per_projection=TEETH, fanout_per_input_tooth=branch_fanout,
                equal_star_fanin_per_output_tooth=output_fanin, cold_refill_fraction=cold,
                warm_refill_fraction=warm, average_refill_fraction=fill_fraction,
                stages=stages, conditional_budget=budget)


def length_and_routing_survey(card):
    """Expected matrix-pump energy for isotropically distributed real row weights."""
    n = RAILS * WIDTH
    results = []
    for length in (5, 8, 10, 12, 15, 20, 25, 30):
        pump_return = 10**(-(RETURN_DB + card["high_db_cm"]*length/10)/20)
        hot_fraction = (1 - COUPLER_FIELD*pump_return)**2
        refill = (1 + (SOURCE_READS-1)*hot_fraction)/((1-COUPLER_FIELD**2)*SOURCE_READS)
        through_db = card["native_idler_db_cm"]*length/10 + INTERSECTION_LOSS_DB
        for bands in (1, 2, 4):
            for rows in (1, 2, 4):
                h = response(card, rows, length, bands)
                inverse_slope = np.mean(1/np.abs(h)**2)
                # The native isometry has constant row norm. With isotropic real
                # W every physical pair has equal expected squared magnitude.
                unit_guided_fj = 1000*inverse_slope/n
                for depth in (1, 2, 4, 8):
                    fanout = RAILS * TEETH // rows
                    fanin = bands * rows * (RAILS // depth)
                    scale2 = fanin*fanout*10**(-RESTORATION_DB/10)
                    preemphasis = np.mean(10**(through_db*np.arange(depth)/10))
                    results.append(dict(length_mm=length, input_subbands=bands, rows=rows,
                        serial_sections=depth, section_firings=RAILS**2*TEETH*bands,
                        mean_weight_pump_fj_mac=unit_guided_fj*refill*scale2*preemphasis))
    return results


if __name__ == "__main__":
    card_name = "reference_low_loss_fig2_gvd"
    card = json.loads((ARCHIVE/"eight-rail-energy-3h/materials/cards.json").read_text())[card_name]
    results = dict(material=card_name, length_mm=LENGTH_MM, return_db_excluding_matrix_guide=RETURN_DB,
        fixed_refill_coupler_field=COUPLER_FIELD, weight_reads=SOURCE_READS,
        photons_per_unit_logical_coordinate=BRIGHTNESS, matrices_seed=83099,
        assumptions="Complex DFG coefficient per square root pJ, small-signal, passive equal fanout and star. Ideal output selectivity and noiseless rescaling in the basis/cascade check. Pump top-up omits depletion and phase error. Noise diagnostic includes only vacuum in one real quadrature before ideal output gain.",
        geometries=[evaluate(rows, card) for rows in (1, 2, 4)],
        length_routing_screen=length_and_routing_survey(card))
    (HERE/"rows.json").write_text(json.dumps(results, indent=2) + "\n")
