"""Reverse-order real-adjoint replay of the fixed-pump four-guide native DFG stage.

Optical fields use the real inner product Re(sum(conj(a) * b)). The DFG core
couples conjugate fields, so a complex-linear conjugate transpose alone cannot
represent the reverse pass. Each visit below reuses the forward pump waveform.
"""

import json
from pathlib import Path

import numpy as np

from gradient_write import N, operator, relative_error, stage_for
from static_input import duplicated_crop


def facet_adjoint(signal, idler, coupling):
    through = np.sqrt(1 - abs(coupling) ** 2)
    return (through * signal + coupling.conjugate() * idler,
            -coupling * signal + through * idler)


def reverse_read(stage, gradients):
    """Launch native output gradients and collect native input adjoints (batch first)."""
    batch = len(gradients)
    period = stage.ns
    result = np.zeros((batch, N), dtype=complex)
    fanout = np.sqrt(stage.B)
    for branch in range(stage.B):
        phase = np.exp(0.53j * branch)  # StaticInput's local idler phase reference.

        # Adjoint of output FFT/period, 4:1 addition, mode adapter and window.
        window = (np.fft.ifft(gradients, n=period) * phase.conjugate()
                  * stage.amp * stage.output_trans / (stage.norm * fanout))
        idler = np.pad(window, ((0, 0), (0, stage.ext)))
        signal = (stage.bleed / phase).conjugate() * idler

        for visit in reversed(range(stage.H)):
            if visit < stage.H - 1:
                signal *= stage.ds
                # Transpose of finite, zero-filled advance. The opposite
                # end is now truncated. Both attenuations keep their sign.
                idler = np.pad(idler[:, :-stage.up] * stage.di, ((0, 0), (stage.up, 0)))
            signal, idler = facet_adjoint(
                signal, idler, stage.facet * np.exp(1j * (np.pi + stage.facet_offset)))
            pump = stage.fields[branch, visit] / phase
            angle = np.abs(pump)
            through = np.cosh(angle)
            mix = np.sinh(angle) * np.divide(
                pump, angle, where=angle != 0, out=np.zeros_like(pump))
            # Forward visit is itself symmetric in real quadrature coordinates.
            signal, idler = (through * signal + mix * idler.conj(),
                             through * idler + mix * signal.conj())
            signal, idler = facet_adjoint(signal, idler, stage.facet)

        # Transpose the duplicated input crop. Each forward sample is an
        # attenuated copy of a single native-time sample. In the reverse
        # direction the short- and long-arm contributions add at that sample.
        gains = duplicated_crop(np.ones((1, period)), stage.H - 1, stage.up, branch)[0]
        signal *= gains * stage.norm * stage.amp / fanout
        indices = (np.arange(signal.shape[1]) + branch * period // stage.B) % period
        folded = np.zeros((batch, period), dtype=complex)
        for row in range(batch):
            np.add.at(folded[row], indices, signal[row])
        result += np.fft.fft(folded)[:, :N]
    return result * np.sqrt(stage.gain)


def trial(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, N]))
    target = rng.normal(size=(N, N))
    target /= np.linalg.norm(target, axis=1, keepdims=True)
    stage = stage_for(target)
    basis = np.eye(N)
    # Independently measure the forward map along both axes for every tooth.
    forward_real = operator(stage)
    forward_imag = stage.flow(1j * basis, mode=None).T * np.sqrt(stage.gain)
    # One row per real output-gradient probe. With this storage convention
    # all target reverse outputs are the rows of W, as columns they are W.T.
    expected = forward_real.real + 1j * forward_imag.real
    observed = reverse_read(stage, basis)
    return dict(
        seed=seed,
        forward_basis_relative_field_error=relative_error(forward_real, target),
        reverse_vs_real_adjoint_relative_error=relative_error(observed, expected),
        signed_in_phase_transpose_relative_error=relative_error(observed.real, target),
        unwanted_quadrature_relative_to_target=float(
            np.linalg.norm(observed.imag) / np.linalg.norm(target)),
        full_native_transpose_relative_field_error=relative_error(observed, target),
    )


if __name__ == "__main__":
    output = dict(
        scope="Numerical reverse-block schedule for the deterministic, fixed-pump "
              "StaticInput model on the 64 native bins at fixed scalar gain. The forward "
              "masks are reused in reverse visit order inside each branch. Assumes "
              "adjoint launch and recombination of the finite guard, reversed idler slip, "
              "reconfigurable facet phases, matched attenuations and appropriate native "
              "mode launch/collection including coherent leak paths. No physical reverse "
              "routing, saturation, fiber return noise, pump depletion, or backward energy "
              "has been modeled. Imaginary output quadrature counts in the full native error.",
        width=N, branches=4, visits_per_branch=16,
        rows=[trial(seed) for seed in (101, 36117, 9026, 9283, 314, 928)],
    )
    Path(__file__).with_name("transpose-reverse.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n")
