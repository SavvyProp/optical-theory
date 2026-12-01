"""Compile an arbitrary real matrix into a sum of phase-masked optical Hankel maps.

The signal and idler grids have equal tooth pitch. The weak-conversion model
retains every generated idler before the output projection.
"""
import argparse

import numpy as np


def compile_slots(weights, real_output=True):
    """Return unit-amplitude input masks and signed complex pump coefficients."""
    weights = np.asarray(weights)
    if (weights.ndim != 2 or weights.shape[0] != weights.shape[1] or
            weights.shape[0] < 2 or weights.shape[0] % 2 or np.iscomplexobj(weights)):
        raise ValueError("Use a real square matrix of even size.")
    n = weights.shape[0]
    rows, columns = np.indices(weights.shape)
    # Each anti-diagonal has its own Fourier series in the original column.
    table = np.zeros((2*n - 1, n))
    table[rows + columns, columns] = weights
    if real_output:
        rates = np.arange(n // 2) + .5
        normalization = 2/n
    else:
        rates = np.arange(n)
        normalization = 1/n
    masks = np.exp(2j * np.pi * np.outer(rates, np.arange(n)) / n)
    pumps = normalization * (masks.conj() @ table.T)
    return masks, pumps


def basis_transfer(masks, pumps):
    """Apply each programmed convolution to all basis inputs, retaining raw idlers."""
    slots, n = masks.shape
    raw_bins = 3*n - 2
    fft_length = 1 << (raw_bins-1).bit_length()
    selected = slice(n-1, 2*n-1)
    raw_sum = np.zeros((n, raw_bins), complex)
    selected_power = 0.
    raw_power = 0.
    for slot in range(slots):
        # Basis inputs are rows. Reversing their spectral order converts
        # linear convolution into the physical sum-index Hankel mapping.
        incident = np.diag(masks[slot])[:, ::-1]
        spectrum = np.fft.fft(incident, n=fft_length, axis=1)
        on_output = np.fft.ifft(spectrum * np.fft.fft(pumps[slot], n=fft_length),
                                axis=1)[:, :raw_bins]
        if slot == slots - 1:
            # Move the data mask to pump and idler in the largest-slope slot.
            # At address s=j+c the pump ramp divided by the idler ramp is d(c).
            step = masks[slot, 1]
            pump_with_ramp = pumps[slot] * step**np.arange(2*n-1)
            plain_input = np.fft.fft(np.eye(n)[:, ::-1], n=fft_length, axis=1)
            raw_idler = np.fft.ifft(plain_input * np.fft.fft(pump_with_ramp, n=fft_length),
                                    axis=1)[:, :raw_bins]
            idler_bins = np.arange(raw_bins) - (n-1)
            np.testing.assert_allclose(raw_idler * step**(-idler_bins), on_output,
                                       rtol=1e-10, atol=1e-12)
        raw_sum += on_output
        powers = abs(on_output)**2
        selected_power += powers[:, selected].sum()
        raw_power += powers.sum()
    return raw_sum.T, selected_power, raw_power


def compare(weights):
    n = len(weights)
    squared_norm = np.sum(weights**2)
    if squared_norm == 0:
        raise ValueError("A nonzero target is required to report relative power and error.")
    rows, columns = np.indices(weights.shape)
    lengths = np.convolve(np.ones(n, dtype=int), np.ones(n, dtype=int))
    anticipated_fraction = np.sum(lengths[rows+columns] * weights**2) / (n * squared_norm)
    target = np.zeros((3*n-2, n))
    selected = slice(n-1, 2*n-1)
    target[selected] = weights
    scales = []
    for real_output in (False, True):
        masks, pumps = compile_slots(weights, real_output)
        raw, selected_power, raw_power = basis_transfer(masks, pumps)
        energy = np.sum(abs(pumps)**2)
        np.testing.assert_allclose(energy, (2 if real_output else 1)*squared_norm/n)
        np.testing.assert_allclose(selected_power / raw_power, anticipated_fraction)
        observable = raw.real if real_output else raw
        error = np.linalg.norm(observable - target) / np.sqrt(squared_norm)
        assert error < 1e-10
        # The passive sum sends 1/sqrt(K) times the field sum to its useful
        # port. Powers here are summed over the complete orthonormal basis.
        useful_fraction = np.sum(abs(observable[selected])**2) / (len(masks)*raw_power)
        np.testing.assert_allclose(useful_fraction, 1/n)
        # Unit incident pump energy across all slots. Ideal equal-amplitude
        # data splitting and coherent fan-in each contribute 1/sqrt(K).
        scales.append(1 / (len(masks) * np.sqrt(energy)))
        if real_output:
            np.testing.assert_allclose(np.sum(raw.imag**2), squared_norm, rtol=1e-10)
            imag_ratio = np.linalg.norm(raw[selected].imag) / np.sqrt(squared_norm)
            half_error = error
    np.testing.assert_allclose((scales[1] / scales[0])**2, 2.)
    return half_error, anticipated_fraction, imag_ratio


def check_two_stage_swap():
    """Feed selected SFG fields directly to a second swap in logical tooth order.

    Ideal band translation, timing, field gain and filtering are granted here
    so that the check isolates the encoding carried by the retained quadratures.
    """
    swap = np.array([[0., 1.], [1., 0.]])
    for projected, cascaded_gain in [(True, 2.), (False, 1.)]:
        masks, pumps = compile_slots(swap, real_output=projected)
        raw, _, _ = basis_transfer(masks, pumps)
        transfer = raw[1:3]  # retained idlers of the two-tooth mixer
        np.testing.assert_allclose(transfer.real, swap, atol=1e-12)
        np.testing.assert_allclose(transfer @ transfer, cascaded_gain * np.eye(2), atol=1e-12)
        if projected:
            # A signed receiver followed by an ideal native comb writer removes Q.
            np.testing.assert_allclose(transfer[:, 0], [0., 1.-1j], atol=1e-12)
            np.testing.assert_allclose(transfer.real @ transfer.real, np.eye(2), atol=1e-12)
        else:
            np.testing.assert_allclose(transfer, swap, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=128, help="even matrix dimension")
    args = parser.parse_args()
    n = args.size
    if n < 2 or n % 2:
        parser.error("Use an even size of at least 2.")
    check_two_stage_swap()
    print("Two-tooth swap applied twice with ideal band alignment: "
          "raw half-slot fields give 2I and full-slot fields give I.")
    rng = np.random.default_rng(732)
    dense = rng.normal(size=(n, n))
    dense /= np.linalg.norm(dense, axis=1, keepdims=True)
    edge = np.zeros((n, n))
    edge[0, 0] = 1.
    print(f"{n//2} slots, {2*n-1} pump teeth, {n} selected of {3*n-2} raw idler bins")
    print("target           real basis error   in-band power before sum   unused in-band field / desired RMS")
    for label, weights in [("dense signed", dense), ("identity", np.eye(n)),
                           ("reversal", np.fliplr(np.eye(n))),
                           ("repeated rows", np.full((n, n), 1/np.sqrt(n))),
                           ("corner entry", edge)]:
        error, fraction, imag = compare(weights)
        print(f"{label:16s} {error:.3g}             {fraction:8.3%}                     {imag:.4f}")
    print("Equal total pump, equal data split and passive fan-in:"
          " half-slot desired real output power / full-slot power = 2.")
    print(f"Desired field power after passive summation / all generated idler power: {1/n:.3%}"
          " in either construction for an isotropic input.")


if __name__ == "__main__":
    main()
