"""First-order finite-pulse screen for a backward idler and two forward fields.

The sign of its boundary condition differs from the co-propagating section.
At the input facet, integrate local generation at retarded time over position.
The launch/return timing, finite support and weight mask all enter this integral.
This screen assumes no idler seed and no depletion, propagation or routing loss.
"""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve, svdvals

PITCH = 0.024
T = 1 / PITCH
C_MM_PS = 0.299792458
ETA = 14.7
RNG_SEED = 20261129
NG_HIGH = 2.355
NG_NATIVE = 2.398


def row(length, teeth, beta_high=NG_HIGH, native=NG_NATIVE, time_samples=384):
    # a,b are times for a point of interaction to be reached from the forward
    # launch, then return to the left facet in the native backward mode, in T.
    a, b = length * np.array([native * 2, beta_high + native]) / (C_MM_PS * T)
    detune = np.arange(teeth) - (teeth - 1) / 2
    j, p = detune[:, None], detune[None, :]
    offset = p - j
    slope = (j * a - p * b)
    nodes, weights = np.polynomial.legendre.leggauss(64)
    full_capture = np.zeros((teeth, teeth), complex)
    for z, weight in zip((nodes + 1) / 2, weights / 2):
        aperture = 1 - abs(b - a) * z
        phase = np.pi * (offset + (j + p) * (a - b) * z)
        full_capture += weight * aperture * np.sinc(aperture * offset) * np.exp(1j * phase)
    width = 2 + max(a, b)
    rng = np.random.default_rng(RNG_SEED)
    target = rng.normal(size=(teeth, 3)) / np.sqrt(teeth)
    probes = rng.normal(size=(5, teeth))
    expected = probes @ target
    wave = np.empty((time_samples, teeth, teeth), complex)
    for k, t in enumerate(max(a,b) / 2 + (np.arange(time_samples) + 0.5) / time_samples):
        lower = max(0, (t - 1) / a, (t - 1) / b)
        upper = min(1, t / a, t / b)
        dz = max(0, upper - lower)
        phase = 2 * np.pi * (offset * t + slope * (upper + lower) / 2)
        wave[k] = dz * np.sinc(slope * dz) * np.exp(1j * phase)
    natural = wave.mean(axis=0)

    def slope_stats(matrix):
        s = svdvals(matrix)
        return dict(condition=float(s.max() / s.min()),
            harmonic_slope_per_pJ=float(ETA * (length/10)**2 / (4*T) / np.mean(1/s**2)))

    coefficients = solve(natural, target)
    native_wave = np.einsum("tj,djk,kl->dtl", probes, wave, coefficients, optimize=True)
    err = np.sqrt(np.mean(abs(native_wave - expected[None])**2) / np.mean(expected**2))
    cw = np.sinc((b-a) * detune)**2
    return dict(length_mm=length, contiguous_teeth=teeth, temporal_grid=time_samples,
        ng_high_modeled=beta_high, ng_native_modeled=native,
        inter_port_native_slip_words=float(b-a), backward_aperture_words=float(b),
        first_row_null_THz=float(1/(T*abs(b-a))),
        central_flat_output_fir_width_words=float(width), natural=slope_stats(natural),
        natural_word_field_rms=float(err), flat_fir=slope_stats(full_capture/width),
        monochromatic_harmonic_slope_per_pJ=float(ETA * (length/10)**2 / (4*T) / np.mean(1/cw)))


def main():
    traces = [row(l, m) for m in (33,66,132) for l in (0.5,1.5,2.,2.5,3.,4.,5.,6.,9.)]
    checks = [row(l,66,time_samples=640) for l in (3.,6.)]
    output = dict(source="https://arxiv.org/html/2407.09464v1", measured_length_mm=6,
        measured_effective_eta_w_cm=14.7, modeled_ng_high=NG_HIGH,
        modeled_ng_native=NG_NATIVE, entries=traces, convergence_checks=checks,
        notes="Linear unseeded section only. No loss or flip-direction bus cascade, no complete circuit energy.")
    (Path(__file__).parent/"counter-screen.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__ == "__main__":
    main()
