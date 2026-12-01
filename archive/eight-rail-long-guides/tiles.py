"""Screen interleaved DFG tiles on the eight-rail MVM's 24 GHz native grid.

Pump tooth s+i is unique when input teeth s have stride R and the R selected
outputs i are adjacent. It also mixes with every other input t, emitting at
s+i-t. With iid zero-mean independent complex weights and inputs of unit
variance, distinct (weight,input) products have zero cross covariance, even
when they land on the same tooth. After calibrating each pump for its intended
pair, expected idler energy from that product is |H(t,s+i-t)/H(s,i)|^2.
Sum over *all* emitted indices before computing the useful fraction. Pump
energy, idler energy, and useful real MACs are three different quantities.
"""
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CARD_SET = HERE.parent / "eight-rail-energy-3h/materials/cards.json"
CARD_NAME = "reference_low_loss_fig2_gvd"
NATIVE_TEETH = 132
MID = (NATIVE_TEETH - 1) / 2
PITCH_THZ = 0.024
C_MM_PS = 0.299792458
WORD_PS = 1 / PITCH_THZ


def mismatch(card, signal, output):
    """Quasi-phase-mismatch relative to comb center, rad/mm; inputs in teeth."""
    ws = 2 * np.pi * PITCH_THZ * signal
    wi = 2 * np.pi * PITCH_THZ * output
    group = (card["ng_high"] - card["ng_signal"]) * ws + (card["ng_high"] - card["ng_idler"]) * wi
    curvature = (card["beta2_high_ps2_km"] * (ws + wi)**2
                 - card["beta2_signal_ps2_km"] * ws**2 - card["beta2_idler_ps2_km"] * wi**2)
    return group / C_MM_PS + 0.5e-6 * curvature


def transfer_power(card, length, mismatch_rad_mm):
    # The pump and signal propagate to the source location, the idler from it.
    field_loss = np.log(10) / 200
    s, i, p = (card[key] * field_loss for key in ("native_signal_db_cm", "native_idler_db_cm", "high_db_cm"))
    exponent = length * (-(s + p - i) + 1j * mismatch_rad_mm)
    integral = np.ones_like(exponent)
    np.divide(np.expm1(exponent), exponent, out=integral, where=exponent != 0)
    return np.abs(np.exp(-length * i) * integral)**2


def tile(card, length, signal, output, fixed_signal_center=None):
    rows, cols = len(output), len(signal)
    addresses = output[:, None] + signal[None, :]
    if len(np.unique(addresses)) != rows * cols:
        raise ValueError("Two desired coefficients share a pump tooth")
    # Dimensions: intended output, input intended by the weight, actual input.
    emitted = addresses[:, :, None] - signal[None, None, :]
    if np.count_nonzero(np.isin(emitted, output)) != rows * cols:
        raise ValueError("Parasitic products enter the selected output band")
    signal_center = signal.mean() if fixed_signal_center is None else fixed_signal_center
    trim = mismatch(card, signal_center, output.mean())
    desired = transfer_power(card, length, mismatch(card, signal[None, :], output[:, None]) - trim)
    actual = transfer_power(card, length, mismatch(card, signal[None, None, :], emitted) - trim)
    emitted_power = actual / desired[:, :, None]
    return dict(entries=rows * cols, inverse_power=np.sum(1 / desired),
                minimum_power=desired.min(), idler_power=emitted_power.sum(),
                out_of_native_power=emitted_power[np.abs(emitted) > MID].sum(),
                emitted_min=emitted.min(), emitted_max=emitted.max(),
                pump_min=addresses.min(), pump_max=addresses.max(), trim=trim)


def summarize(card, length, observations):
    useful = sum(o["entries"] for o in observations)
    generated = sum(o["idler_power"] for o in observations)
    nominal = card["eta_norm_sfg_w_inv_cm2"] * (length / 10)**2 / (4 * WORD_PS)
    return dict(
        guide_length_mm=length, shots_per_spectral_block=len(observations), spectral_coefficients=useful,
        harmonic_slope_per_pj=nominal * useful / sum(o["inverse_power"] for o in observations),
        worst_intended_power_relative_to_lossless_matched_db=10 * np.log10(min(o["minimum_power"] for o in observations)),
        desired_fraction_generated_idler=useful / generated,
        outside_native_fraction_generated_idler=sum(o["out_of_native_power"] for o in observations) / generated,
        emitted_extrema_teeth_from_native_center=[min(o["emitted_min"] for o in observations),
                                                  max(o["emitted_max"] for o in observations)],
        pump_extrema_teeth_from_high_center=[min(o["pump_min"] for o in observations),
                                             max(o["pump_max"] for o in observations)],
        qpm_trim_rad_mm_range=[min(o["trim"] for o in observations), max(o["trim"] for o in observations)],
    )


def survey():
    card = json.loads(CARD_SET.read_text())[CARD_NAME]
    native = np.arange(NATIVE_TEETH) - MID
    full, segmented, local = [], [], []
    for length in (1, 10, 20, 30):
        for rows in (1, 2, 4):
            # Each of N/R output groups visits every one of R input residue classes.
            observations = [tile(card, length, native[a::rows], native[b:b + rows])
                            for b in range(0, NATIVE_TEETH, rows) for a in range(rows)]
            summary = summarize(card, length, observations)
            if summary["spectral_coefficients"] != NATIVE_TEETH**2:
                raise ValueError("Incomplete native block")
            full.append(dict(rows=rows, cols=NATIVE_TEETH // rows, **summary))
            if length == 20:
                # The same output guide can see more than one input chunk. A
                # fixed grating normally has the same trim on all its shots.
                chunks = 2
                for trim_rule in ("tile_midpoint", "output_only"):
                    entry = []
                    widths = set()
                    for b in range(0, NATIVE_TEETH, rows):
                        output = native[b:b + rows]
                        for a in range(rows):
                            for selected in np.array_split(native[a::rows], chunks):
                                widths.add(len(selected))
                                center = None if trim_rule == "tile_midpoint" else 0
                                entry.append(tile(card, length, selected, output, center))
                    summary = summarize(card, length, entry)
                    if summary["spectral_coefficients"] != NATIVE_TEETH**2:
                        raise ValueError("Segmented schedule misses spectral coefficients")
                    segmented.append(dict(rows=rows, column_widths=sorted(widths), chunks_per_residue=chunks,
                                          trim_rule=trim_rule, **summary))
        if length != 1:
            for rows, cols in ((1, 66), (2, 33), (4, 16), (1, 33), (2, 16), (4, 8)):
                signal = (np.arange(cols) - (cols - 1) / 2) * rows
                output = np.arange(rows) - (rows - 1) / 2
                local.append(dict(rows=rows, cols=cols,
                                  **summarize(card, length, [tile(card, length, signal, output)])))
    return dict(
        material_card=CARD_NAME, pitch_ghz=PITCH_THZ * 1000, physical_teeth_per_native_rail=NATIVE_TEETH,
        accounting="Single-pass weak undepleted DFG. Fresh optical energy at the chip. Harmonic slope includes "
                   "distributed native/pump loss. Generation, package, fanout, output collection, gain, RF, "
                   "finite filters, noise and pump reuse are outside this primitive screen.",
        statistics="Independent unit-variance zero-mean input and weight values. Program each pump tooth by "
                   "dividing its target coefficient by the complex desired transfer. Each other product "
                   "adds |H(actual)/H(desired)|² to expected generated-idler energy. The desired share divides "
                   "the summed wanted idler energy by all generated idler energy. The harmonic slope already "
                   "prices the desired coefficients. Do not multiply it by this share again.",
        optical_aperture="17,424 complex spectral coefficients per 132×132 native block across both parities. "
                         "Full-span results cover all physical pairs; signed-real useful work for the whole "
                         "eight-rail MVM remains 1024² MACs. Pump teeth extend to ±131 on a 267-address grid "
                         "with two guard teeth at each end. All emitted idler indices are summed, including "
                         "outside the 132-tooth handoff. The quadratic dispersion extrapolation outside that "
                         "band affects the estimated parasitic share.",
        trim="Each tile uses one uniform grating whose mismatch vanishes at the mean signal and mean output "
             "frequency of that tile, with quadratic dispersion included. These are static trims if tiles "
             "are spatial. Reusing a guide across centers requires compatible access or retuning.",
        segmented_trim="For a complete 20 mm block split each residue into two nearly equal chunks. A tile-midpoint "
                       "grating matches both signal/output group centers (separate hardware, retuning, or frequency "
                       "registration per distinct center). The output-only control uses one static grating per "
                       "row group centered at native signal offset zero for all column chunks.",
        full_native_block=full, segmented_native_block=segmented, local_centered_examples=local,
    )


if __name__ == "__main__":
    (HERE / "tiles.json").write_text(json.dumps(survey(), indent=2, allow_nan=False) + "\n")
