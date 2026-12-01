"""Compile shifted copies of a comb through isolated residues of a long DFG guide.

Run with OPENBLAS_NUM_THREADS=1 for the small dense linear systems. Energies,
gain and accuracy of a loaded physical circuit are outside this weak-field test.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent
CARD_PATH = ARCHIVE / "eight-rail-energy-3h/materials/cards.json"
TRAINING = (ARCHIVE / "2026-11-29-mvm-design-search/results/tile-scaling-1k-2k"
            / "eight-rail-split/training-evaluation")
sys.path.insert(0, str(TRAINING))
from write_model import native_encoder


def guide_kernel(card, teeth, pitch_thz, stride):
    """Map one pump address 2k to the native output i via input j=2k-i."""
    c = 0.299792458  # mm/ps
    ng_signal, ng_partial, ng_pump = (card[k] for k in ("ng_signal", "ng_idler", "ng_high"))
    length_mm = c / (abs(ng_signal - ng_partial) * pitch_thz * stride)
    center = (teeth - 1) / 2
    output, pump_half = np.indices((teeth, teeth))
    signal = 2 * pump_half - output
    ws = 2 * np.pi * pitch_thz * (signal - center)
    wi = 2 * np.pi * pitch_thz * (output - center)
    mismatch = ((ng_pump - ng_signal) * ws + (ng_pump - ng_partial) * wi) / c
    mismatch += 0.5e-6 * (card["beta2_high_ps2_km"] * (ws + wi)**2
                          - card["beta2_signal_ps2_km"] * ws**2
                          - card["beta2_idler_ps2_km"] * wi**2)
    # Field attenuation from power dB/cm to nepers/mm. The partial travels
    # from its generation position z to the output facet, the inputs from 0 to z.
    alpha_signal, alpha_partial, alpha_pump = (card[k] * np.log(10) / 200 for k in
                                                ("native_signal_db_cm", "native_idler_db_cm", "high_db_cm"))
    q = length_mm * (1j * mismatch - alpha_signal - alpha_pump + alpha_partial)
    # Integral normalized to the amplitude of a lossless phase-matched guide of this length.
    integral = np.ones_like(q)
    np.divide(np.expm1(q), q, out=integral, where=q != 0)
    transfer = np.exp(-alpha_partial * length_mm) * integral
    present = ((output - pump_half) % stride == 0) & (signal >= 0) & (signal < teeth)
    return length_mm, np.where(present, transfer, 0), np.sinc(np.diag(mismatch) * length_mm / (2*np.pi))**2


def compile_pumps(kernel, target):
    """Solve T[i,l] = sum_{r,k} A[i,k] P[k,r] [l = 2k-i-r (mod F)].

    Slot r places the original tooth (j-r) mod F at physical input j. Taking
    the Fourier transform along target columns leaves one solve against A for
    each Fourier mode. The two known exponential factors have unit magnitude.
    """
    teeth = len(kernel)
    address = np.arange(teeth)
    phase = np.exp(2j * np.pi * np.outer(address, address) / teeth)
    rhs = np.fft.fft(target, axis=1) / phase
    positive_transform = phase**2 * np.linalg.solve(kernel, rhs)
    return np.fft.fft(positive_transform, axis=1) / teeth


def sum_slot_fields(kernel, pumps):
    """Recover the full transfer on every basis input by explicit physical index sums."""
    teeth = len(kernel)
    output, pump_half = np.nonzero(kernel)
    signal = 2 * pump_half - output
    amplitude = kernel[output, pump_half]
    result = np.zeros_like(kernel)
    for slot in range(teeth):
        logical_input = (signal - slot) % teeth
        np.add.at(result, (output, logical_input), amplitude * pumps[pump_half, slot])
    return result


def test_cascade(kernel, encoder, rails, rng):
    """Compile each block of two independent real matrices and pass emitted native fields directly."""
    teeth, width = encoder.shape
    n = rails * width
    x = rng.normal(size=(n, 3))
    field = encoder @ x.reshape(rails, width, -1)
    checks = []
    for _ in range(2):
        weights = rng.normal(size=(n, n)) / np.sqrt(n)
        emitted = np.zeros_like(field)
        all_basis_error = 0.
        all_basis_signal = 0.
        max_basis_error = 0.
        for row in range(rails):
            for col in range(rails):
                block = weights[row*width:(row+1)*width, col*width:(col+1)*width]
                expected = encoder @ block
                # The high pump converts the conjugated native signal. The
                # existing complex isometry E encodes real logical coordinates.
                target = expected @ encoder.T
                response = sum_slot_fields(kernel, compile_pumps(kernel, target))
                error = response @ encoder.conj() - expected
                all_basis_error += np.linalg.norm(error)**2
                all_basis_signal += np.linalg.norm(expected)**2
                max_basis_error = max(max_basis_error, float(np.max(np.abs(error))))
                emitted[row] += response @ field[col].conj()
        x = weights @ x
        expected_field = encoder @ x.reshape(rails, width, -1)
        native_error = np.linalg.norm(emitted - expected_field) / np.linalg.norm(expected_field)
        checks.append(dict(relative_all_1024_column_error=float(np.sqrt(all_basis_error / all_basis_signal)),
                           maximum_single_basis_field_residual=max_basis_error,
                           relative_native_field_error_three_vectors=float(native_error)))
        field = emitted
    if any(max(layer.values()) > 1e-9 for layer in checks):
        raise ValueError(f"Native basis or cascade failed: {checks}")
    return checks


def study():
    card_name = "narrow_ridge_model"
    card = json.loads(CARD_PATH.read_text())[card_name]
    rails, stride, pitch_thz = 8, 8, 0.024
    encoder = native_encoder()
    teeth, width = encoder.shape
    length_mm, kernel, matched_phase_power = guide_kernel(card, teeth, pitch_thz, stride)
    singular = np.linalg.svd(kernel, compute_uv=False)
    seed = 220028
    rng = np.random.default_rng(seed)
    target = (rng.normal(size=kernel.shape) + 1j * rng.normal(size=kernel.shape)) / np.sqrt(2 * teeth)
    recovered = sum_slot_fields(kernel, compile_pumps(kernel, target))
    error = float(np.max(np.abs(recovered - target)))
    if error > 1e-9:
        raise ValueError(f"Physical tooth basis failed: {error}")
    installed = rails**2 * stride
    counts = [len(range(residue, teeth, stride)) for residue in range(stride)]
    return dict(
        scope="Weak undepleted DFG transfer, single-pass distributed loss and quadratic dispersion. "
              "Finite-packet leakage, router loss, pump peaks, nonlinear depletion, noise, restoration "
              "gain, switching energy, installed area and sustainable rate require a physical replay.",
        material_card=card_name, seed=seed, rails=rails, coordinates_per_rail=width,
        physical_teeth_per_rail=teeth, tooth_pitch_ghz=1000*pitch_thz, stride=stride, length_mm=length_mm,
        schedule=dict(
            shifted_input="In slot r the physical signal tooth j carries the native field from (j-r) mod 132.",
            pump="In class s, activate 2k for k=s mod 8 on the 24 GHz sum-frequency address grid. Complex "
                 "pump coordinates are calibrated to the single-pass transfer including leakage to other outputs.",
            optical_route="A cyclic wavelength relabeler (including wrap) supplies all 132 shifted copies. "
                          "An interleaver routes each copy into eight wavelength classes. Filter generated "
                          "teeth outside the native grid and WDM-multiplex the eight disjoint output classes. "
                          "Sum eight source-rail contributions and 132 slots coherently. This model assumes "
                          "a retained input and accumulator outside the nonlinear guide and known path phases. "
                          "A wavelength-preserving AWGR alone cannot shift carrier frequencies.",
            pass_count="Each shift copy traverses one long guide once per destination block and native class. "
                       "The running sum and the stored input stay out of the long guide.",
            shifts_per_vector=teeth, guides_per_128_by_128_block=stride, array_dfg_guides=installed,
            guide_visits_per_vector=installed*teeth, useful_real_macs_per_vector=(rails*width)**2,
            useful_real_macs_per_guide_visit=(rails*width)**2/(installed*teeth),
            active_weight_teeth_per_residue=counts,
            occupied_pump_span_ghz_max_per_guide=(max(counts)-1)*2*stride*pitch_thz*1000,
            programmed_complex_slots_per_array_matrix=rails**2*teeth**2),
        weak_kernel=dict(convention="Field relative to a lossless phase-matched pair of equal length, "
                                    "with output-only propagation phase referred to the receiver.",
                         min_desired_pair_phase_only_power=float(matched_phase_power.min()),
                         min_desired_pair_power_with_guide_loss=float(min(abs(np.diag(kernel))**2)),
                         condition_number=float(singular.max()/singular.min()),
                         minimum_singular_value=float(singular.min()),
                         mean_inverse_squared_singular_value=float(np.mean(1/singular**2)),
                         arbitrary_complex_132_by_132_max_basis_residual=error),
        native_cascade=test_cascade(kernel, encoder, rails, rng))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"diagonal.json")
    args = parser.parse_args()
    result = study()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{args.out}  kernel condition {result['weak_kernel']['condition_number']:.3f}")
