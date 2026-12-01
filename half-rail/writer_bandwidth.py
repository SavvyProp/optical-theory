"""Small-signal SFG into each weight bin for fixed, contiguous row-frequency banks."""
import argparse
import json
from pathlib import Path

import numpy as np

from training import Port
from optical_model import CARDS, mismatch


def evaluate(port, rows_at_once, length, card):
    # All eight spatial error rails reuse the same physical frequency indices.
    f = (port.active - (port.slots-1)/2) * port.spacing_ghz/1000  # THz
    groups = f.reshape(rows_at_once, -1)
    grating_centers = np.repeat(groups.mean(axis=1), groups.shape[1])
    dk = mismatch(f[None, :], f[:, None], card) - mismatch(0., grating_centers[:, None], card)
    # Native input field attenuation along z and generated pump attenuation from z to L.
    loss = np.log(10.)/200
    a_s, a_i, a_p = [loss*card[key] for key in ("native_signal_db_cm","native_idler_db_cm","high_db_cm")]
    z = length*(a_p-a_s-a_i-1j*dk)
    h = np.ones_like(z)
    np.divide(np.expm1(z), z, out=h, where=z != 0)
    matched = np.sqrt(card["eta_norm_sfg_w_inv_cm2"])*length/10 * np.exp(-a_p*length)
    h *= matched
    # Ideal broadband receiver at its port, one adjustable scalar on each row error tone.
    scalar = h.conj().sum(axis=1) / np.sum(abs(h)**2, axis=1)
    residual = abs(scalar[:,None]*h-1)
    # Cancel the first-order phase of a field generated halfway along the guide
    # with a fixed relative timing trim on the saved signal comb.
    trim_ps = (card["ng_high"]-card["ng_signal"])*length/(2*.299792458)
    trimmed = h * np.exp(2j*np.pi*f*trim_ps)
    trim_scalar = trimmed.conj().sum(axis=1)/np.sum(abs(trimmed)**2, axis=1)
    trimmed_residual = abs(trim_scalar[:,None]*trimmed-1)
    return {
        "sfg_guides": port.rails*rows_at_once, "length_mm": length,
        "slots_per_write": port.size//rows_at_once,
        "phase_matched_power_ratio_per_w": float(matched**2),
        "median_pair_power_ratio_per_w": float(np.median(abs(h)**2)),
        "worst_pair_power_ratio_per_w": float(np.min(abs(h)**2)),
        "rms_after_one_complex_scalar_per_row": float(np.sqrt(np.mean(residual**2))),
        "worst_row_rms_after_scalar": float(np.max(np.sqrt(np.mean(residual**2, axis=1)))),
        "max_row_scalar_rel_to_matched_field": float(np.max(abs(scalar))*matched),
        "fixed_input_phase_slope_ps": float(trim_ps),
        "rms_after_delay_and_row_scalar": float(np.sqrt(np.mean(trimmed_residual**2))),
        "worst_row_rms_after_delay_and_scalar": float(np.max(np.sqrt(np.mean(trimmed_residual**2, axis=1)))),
        "worst_pair_inverse_field_rel_to_matched": float(matched/np.min(abs(h))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    design = json.loads((Path(__file__).with_name("design.json")).read_text())
    material = design["material"]
    port = Port(design["size"], design["width"], spacing_ghz=design["pitch_ghz"])
    samples = [evaluate(port, m, length, CARDS[material]) for m in (1, 8, 64)
               for length in (0.35, 0.75, 1.5, 3., 5., 10.)]
    result = json.dumps({"material": material, "model": "undepleted monochromatic SFG, ideal timing and scalar row calibration",
                         "width": port.teeth, "pitch_ghz": port.spacing_ghz, "samples": samples}, indent=2) + "\n"
    if args.out:
        args.out.write_text(result)
    print(result, end="")
