"""Equivalent array contractions and combined dispersive half-steps for the archived solver."""
import numpy as np
import stationary
from banked_star import NativeBanks, propagate

_base_init = stationary.StaticBlock.__init__
_base_apply = stationary.StaticBlock.apply
_base_mix = NativeBanks.one_mix


def _init(self, op, bi, bo):
    # The contraction below uses the exact factorization instead of the complex64
    # tensor cached by the original routine for short combs.
    fit_steps = op.c['fit_steps']
    op.c['fit_steps'] = 0
    try:
        _base_init(self, op, bi, bo)
    finally:
        op.c['fit_steps'] = fit_steps


def _apply(self, x, back=False):
    value = np.zeros_like(x)
    for arm, coeff in enumerate(self.coeff):
        gate = self.gate[:,arm,:]
        if back:
            value += (x @ coeff.conj()) * gate
        else:
            value += (x * gate) @ coeff.T
    return value


def _mix(self, signal, idler, pump):
    c = self.c
    if not c['distributed'] or c['idler_walk_ps'] or c.get('adaptive_rk'):
        return _base_mix(self,signal,idler,pump)
    slices = c['slices']
    if not hasattr(self,'_pump_phase_pair'):
        delta = .001*c['pitch']
        phase = np.exp(-1j*np.pi*(self.freq-(self.f-1))*delta*c['walk_ps']/slices)
        self._pump_phase_pair = phase**(1-slices), phase**2
    outer, middle = self._pump_phase_pair
    def shift_in_place(phase):
        pump[:] = np.fft.ifft(np.fft.fft(pump,axis=-1)*phase,axis=-1)
    shift_in_place(outer)
    for step in range(slices):
        if step: shift_in_place(middle)
        signal /= slices
        idler /= slices
        pump /= slices
        propagate(signal.size,signal,idler,pump,c.get('rk_substeps',1))
        signal *= slices
        idler *= slices
        pump *= slices
    shift_in_place(outer)


def install():
    stationary.StaticBlock.__init__ = _init
    stationary.StaticBlock.apply = _apply
    NativeBanks.one_mix = _mix


def uninstall():
    stationary.StaticBlock.__init__ = _base_init
    stationary.StaticBlock.apply = _base_apply
    NativeBanks.one_mix = _base_mix
