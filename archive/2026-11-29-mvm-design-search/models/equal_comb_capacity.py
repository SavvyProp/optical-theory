"""Compare three exact signed-real MVM encodings at width 256 in weak SFG."""

import numpy as np

from hankel_fourier_sum import basis_transfer, compile_slots
from search_circulant import fold, tile_pumps


def compare(target):
    n = len(target)
    if n == 0 or target.shape != (n, n) or n % 4 or not np.isrealobj(target):
        raise ValueError("Use a signed-real square matrix with width divisible by four.")

    masks, kernels = compile_slots(target, real_output=True)
    linear, _, _ = basis_transfer(masks, kernels)
    hankel = linear[n - 1:2 * n - 1].real

    # The same physical input lattice is used for both interleaved encodings.
    # Input c has address 2*c. All n basis inputs propagate together.
    basis = np.zeros((n, 2 * n - 1))
    basis[np.arange(n), 2 * np.arange(n)] = 1
    fft_length = 1 << (4 * n - 1).bit_length()
    incident = np.fft.fft(basis, n=fft_length)
    programs, rotations = tile_pumps(target)
    circular = np.zeros_like(target, dtype=float)
    direct = np.zeros_like(circular)
    selected = 2 * (n - 1) + np.arange(4)
    addresses = selected[:, None] - 2 * np.arange(n)

    for visit in range(n // 4):
        # Two circular programs use opposite pump parities. The SFG idlers
        # retain that parity since the data occupies only even addresses.
        pump = np.empty(2 * n, dtype=complex)
        pump[::2], pump[1::2] = programs[2 * visit:2 * visit + 2]
        raw = np.fft.ifft(incident * np.fft.fft(pump, n=fft_length))
        for parity in (0, 1):
            bins = raw[:, parity:4 * n - 2:2]
            signed, _ = fold(bins, n)
            circular += (signed * rotations[2 * visit + parity]).real.T

        # Each of four selected idlers reads one real row. Two select I and
        # two select Q of the complex pump coefficients at their addresses.
        rows = slice(4 * visit, 4 * visit + 4)
        pump = np.zeros(2 * n + 2, dtype=complex)
        pump.real[addresses[:2]] = target[rows][:2]
        pump.imag[addresses[2:]] = target[rows][2:]
        raw = np.fft.ifft(incident * np.fft.fft(pump, n=fft_length))[:, selected]
        direct[rows] = np.column_stack((raw[:, :2].real, raw[:, 2:].imag)).T

    return {"fixed-mask Hankel": hankel, "two circular programs": circular, "four rows": direct}


if __name__ == "__main__":
    target = np.random.default_rng(10261).normal(size=(256, 256))
    target /= np.linalg.norm(target, axis=1, keepdims=True)
    for name, result in compare(target).items():
        np.testing.assert_allclose(result, target, atol=1e-11, rtol=0)
        relative_error = np.linalg.norm(result - target) / np.linalg.norm(target)
        print(f"{name}: relative Frobenius error {relative_error:.3g}")
