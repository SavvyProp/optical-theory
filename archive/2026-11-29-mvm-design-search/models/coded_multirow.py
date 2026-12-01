"""Two signed-real SFG coefficients per complex pump address.

Run with NumPy/SciPy. --propagate includes depletion, balanced readout and restoration.
"""
import argparse
from dataclasses import dataclass, replace
from math import pi, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.signal import convolve

from multirow_energy import Tile, budget, input_transmissions
from sfg_system import COUPLING, Design, N, SIGNAL_PHOTON_FJ, mix, to_spectrum, to_time


@dataclass(frozen=True)
class Layout:
    columns: int = 128
    stride: int = 1
    group: int = 64
    split_readout: bool = False  # I/Q receiver control, both projections on same tone

    dimension: int = N

    def __post_init__(self):
        if self.columns <= 0 or self.stride <= 0 or self.dimension % self.columns:
            raise ValueError("Input width must partition the vector.")
        if self.stride % self.port_stride or self.dimension % (self.columns * self.port_stride):
            raise ValueError("Port and pump grids must partition into complete residue tiles.")
        if self.group <= 0 or self.dimension % self.group or self.group % self.rows:
            raise ValueError("Group size must contain complete row tiles and divide the matrix dimension.")

    @property
    def rows(self):
        return 2 * self.stride

    @property
    def port_stride(self):
        # A finer pump/idler grid can also place all C native data tones on
        # widely spaced internal bins without physically shifting the data.
        return min(self.stride, self.dimension // self.columns)

    @property
    def inputs(self):
        return self.stride * np.arange(self.columns)

    @property
    def outputs(self):
        indices = np.arange(self.rows)
        if self.split_readout:
            indices %= self.stride
        return self.inputs[-1] + indices

    @property
    def tones(self):
        return int(self.outputs.max() + 1)

    def column_groups(self):
        for block in range(0, self.dimension, self.port_stride * self.columns):
            for residue in range(self.port_stride):
                yield block + residue + self.port_stride * np.arange(self.columns)


def pump_for(layout, weights):
    addresses = layout.outputs[:, None] - layout.inputs
    d = layout.stride
    pump = np.zeros(layout.tones, complex)
    pump.real[addresses[:d]] = weights[:d]
    pump.imag[addresses[d:]] = weights[d:]
    return pump


def demodulate(layout, fields):
    rotated = fields.copy()
    rotated[..., layout.stride:] *= -1j
    return rotated


def verify(layout):
    rng = np.random.default_rng(7832)
    w = rng.normal(size=(layout.rows, layout.columns))
    pump = pump_for(layout, w)
    np.testing.assert_allclose(np.vdot(pump, pump), np.sum(w**2))
    # Independent way to reconstruct the transfer: launch every basis vector
    # on the actual sparse input grid and convolve as in a weak SFG guide.
    for c in range(layout.columns):
        x = np.zeros(layout.inputs[-1] + 1)
        x[layout.inputs[c]] = 1.
        z = convolve(x, pump, method="auto")[layout.outputs]
        np.testing.assert_allclose(demodulate(layout, z).real, w[:, c], atol=1e-12)
    np.testing.assert_array_equal(np.sort(np.concatenate(list(layout.column_groups()))), np.arange(layout.dimension))


def operating_point(layout, slope, pack, isolated=True):
    d = Design(slope_ratio=slope, weight_efficiency=.25*pack)
    if layout.split_readout:
        d = replace(d, collection=d.collection / 2)
    # Shape-independent charge variance bound for unit-norm rows and white
    # input: one useful real field plus at most one unit-RMS unused quadrature.
    t = Tile(layout.rows, layout.columns, layout.group)
    return d, budget(t, d, isolated=isolated, quadrature_load=2.)


def nonlinear(layout, d, b, w, x, signs, samples=1024, steps=24, visit_transmission=None):
    """Broad, flat, dispersionless three-wave propagation in one rectangular symbol."""
    # Leave at least a factor of two above the initial linear product support.
    # Depleted-wave spectral broadening still requires the refinement check.
    minimum_samples = 2 * (int(layout.inputs[-1]) + layout.tones)
    if samples < minimum_samples:
        raise ValueError(f"Use at least {minimum_samples} time samples for this geometry; "
                         "the full 128-row pass has its own screening model.")
    if len(w) % layout.group:
        raise ValueError("A propagation run needs complete data-copy groups.")
    tiles = N // layout.columns
    scale = sqrt(tiles * b.signal / (d.collection * b.transfer))
    tile = Tile(layout.rows, layout.columns, layout.group)
    amplitudes = np.sqrt(input_transmissions(tile, d, visit_transmission))
    hops = np.append(amplitudes[1:] / amplitudes[:-1], 1.0)
    coupling_scale = sqrt(d.slope_ratio)
    answer = np.zeros((len(x), len(w)), complex)
    for cols in layout.column_groups():
        bins = np.zeros((len(x), samples), complex)
        bins[:, layout.inputs] = scale * signs[cols] * x[:, cols]
        initial = to_time(bins, samples)
        for group in range(0, len(w), layout.group):
            data = initial.copy()
            for offset in range(0, layout.group, layout.rows):
                rows = slice(group + offset, group + offset + layout.rows)
                pump = pump_for(layout, w[rows][:, cols] * signs[cols])
                visit = offset // layout.rows
                allocation = sqrt(b.transfer) / (amplitudes[visit] * COUPLING)
                # Scale all fields at fixed archived COUPLING to obtain the new
                # slope, while retaining back-action from all generated bands.
                residual, idler = mix(data * coupling_scale, to_time(allocation*pump, samples),
                                      np.zeros_like(data), steps)
                z = to_spectrum(idler)[:, layout.outputs] / coupling_scale
                answer[:, rows] += demodulate(layout, z)
                data = hops[visit] * residual / coupling_scale
    return answer / (scale * sqrt(b.transfer))


def rms(x):
    return np.sqrt(np.mean(abs(x)**2))


def field_tests(layout, d, b, calibrate):
    rng = np.random.default_rng(942)
    signs = rng.choice([-1., 1.], size=N)
    w = rng.normal(size=(N, N))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    x = rng.uniform(-sqrt(3), sqrt(3), size=(12, N))
    gain = 1.
    if calibrate:
        # One fixed scalar from another full matrix and another set of inputs.
        # Apply it to raw signed charge, including its shot and reset noise.
        factory = np.random.default_rng(34756)
        weights = factory.normal(size=(N, N))
        weights /= np.linalg.norm(weights, axis=1, keepdims=True)
        probes = factory.uniform(-sqrt(3), sqrt(3), size=(12, N))
        observed = nonlinear(layout, d, b, weights, probes, signs).real
        gain = np.sum(observed * (probes @ weights.T)) / np.sum(observed**2)
    print(f"  analog charge-to-drive gain {gain:.5f} times nominal")
    z = nonlinear(layout, d, b, w, x, signs)
    target = x @ w.T
    fine = nonlinear(layout, d, b, w[:layout.group], x[:1], signs, samples=2048, steps=48)
    refinement = rms(fine-z[:1, :layout.group]) / rms(target[:1, :layout.group])
    assert refinement < .001
    print(f"  dense deterministic {rms(gain*z.real-target)/rms(target):.3%}; "
          f"unused field {rms(z.imag)/rms(target):.3f} x target RMS; refinement {refinement:.3%}")
    draws = (64,) + z.shape
    reset = 2*1.380649e-23*300*d.reset_cap_ff*1e-15/(1.602176634e-19)**2
    for degrees in (0., 1., 3., 5.):
        phase = degrees * pi/180
        signal = sqrt(b.signal) * z * np.exp(-1j*phase)
        lo = sqrt(b.reference)
        plus = rng.poisson(abs(signal+lo)**2/2, size=draws)
        minus = rng.poisson(abs(signal-lo)**2/2, size=draws)
        estimates = (plus-minus + rng.normal(0, sqrt(reset + d.receiver_electrons_rms**2), draws)
                     ) / (2*lo * sqrt(b.signal))
        regenerated = np.clip(gain*estimates+rng.normal(0, d.output_field_error, draws), -d.clip, d.clip)
        print(f"  LO {degrees:g} deg: restored field {rms(regenerated-target)/rms(target):.3%}")
    # Put the data and pump in their high-crest phase patterns despite the fixed code.
    for label, alignment in (("uniform positive", np.ones(N)), ("phase-mask aligned", signs)):
        x = alignment[None, :]
        w = np.tile(alignment/sqrt(N), (layout.group, 1))
        z = nonlinear(layout, d, b, w, x, signs, steps=96)
        target = x @ w.T
        fine = nonlinear(layout, d, b, w, x, signs, samples=2048, steps=192)
        assert rms(z-fine)/rms(target) < .001
        print(f"  {label}: desired {target[0,0]:.2f}, "
              f"preclip field error {rms(gain*z.real-target)/rms(target):.2%}, "
              f"restored noiseless error {rms(np.clip(gain*z.real,-d.clip,d.clip)-target)/rms(target):.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--propagate", action="store_true")
    parser.add_argument("--calibrate", action="store_true", help="apply one off-line analog gain at every row")
    parser.add_argument("--interior", action="store_true", help="test the per-link photon operating point")
    parser.add_argument("--slope", type=float, default=10.)
    parser.add_argument("--columns", type=int, default=128)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--group", type=int, default=64)
    parser.add_argument("--pack", type=float, default=.5,
                        help="useful pump fraction from I/Q packing (.5 for a two-port hybrid, 1 for native I/Q)")
    args = parser.parse_args()
    if not 0 < args.pack <= 1 or args.slope <= 0:
        parser.error("pack must be in (0,1] and slope must be positive")
    layout = Layout(args.columns, args.stride, args.group)
    for cols, stride in ((64,1), (128,1), (64,2), (32,4), (128,2), (128,64)):
        test = Layout(cols, stride, max(64, 2*stride))
        verify(test)
        verify(replace(test, split_readout=True))
        print(f"{test.rows}x{cols}: {test.tones} complex tones, {cols*test.rows} signed MAC/visit, "
              f"{N*N//(cols*test.rows)} aggregate guide visits/MVM")
    # A legal dark row can have a bright orthogonal field from another row.
    w = np.zeros((layout.rows, layout.columns))
    w[layout.stride, 1] = 1.
    z0 = pump_for(layout, w)[layout.outputs[0]]
    assert np.isclose(z0, 1j)
    print(f"Dark-row leakage at 1 degree: {(z0*np.exp(-1j*pi/180)).real:.5f} field units")

    d, b = operating_point(layout, args.slope, args.pack, not args.interior)
    for candidate in (layout, replace(layout, split_readout=True)):
        for slope, pack in ((1., .5), (1., 1.), (args.slope, args.pack), (8., .5), (16., .5)):
            _, repeated = operating_point(candidate, slope, pack, False)
            _, isolated = operating_point(candidate, slope, pack)
            print(f"split I/Q {candidate.split_readout}, G={candidate.group}, slope={slope:g}x, "
                  f"pack={pack:g}: repeated {repeated.total:.3f}, isolated {isolated.total:.3f} fJ/MAC")
        for isolated in (False, True):
            threshold = brentq(lambda s: operating_point(candidate, s, args.pack, isolated)[1].total-10., .05, 200.)
            print(f"  threshold at pack {args.pack:g}, isolated {isolated}: {threshold:.3f}x")
    print(f"Selected {'interior' if args.interior else 'isolated'}: pump {b.pump:.3f}, output carrier {b.regen:.3f}, LO {b.lo:.3f}, "
          f"receiver+driver+control {b.electronic:.3f}, first launch+driver {b.initial:.3f} fJ/MAC; "
          f"t²={b.transfer:.6f}, signal {b.signal:.2f}, LO {b.reference:.0f} photons/row, "
          f"port {b.port_photons:.0f} photons/unit tooth or "
          f"{b.port_photons*N*SIGNAL_PHOTON_FJ/1000:.3f} pJ/vector")
    if args.propagate:
        field_tests(layout, d, b, args.calibrate)


if __name__ == "__main__":
    main()
