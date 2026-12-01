"""Cyclic AWGR and modular residue selector on an integer carrier chart.

Frequencies are in units of the base tooth pitch. Time for a causal, contiguous
packet is in periods of that pitch. Triangular/rectangular slab spectra and
dispersion of a fabricated AWGR need measurement. This compact Fourier-arm
model is a passive, exactly unitary carrier router before optical insertion loss.
"""
from dataclasses import dataclass
from itertools import product
from math import prod
import numpy as np


@dataclass(frozen=True)
class Router:
    radix: int
    preceding_stride: int = 1
    loss_db: float = 0.
    arm_phase: tuple = ()
    arm_delay_error_periods: tuple = ()

    def __post_init__(self):
        if not 2 <= self.radix <= 8 or self.preceding_stride < 1 or self.loss_db < 0:
            raise ValueError("Use physical radix 2 through 8, positive stride and nonnegative loss.")
        for errors in (self.arm_phase, self.arm_delay_error_periods):
            if errors and len(errors) != self.radix:
                raise ValueError("One error per Fourier arm.")

    def delay(self):
        return (np.arange(self.radix) / (self.radix * self.preceding_stride)
                + (np.asarray(self.arm_delay_error_periods) if self.arm_delay_error_periods else 0.))

    def paths(self, output_port=0, input_port=0):
        q = np.arange(self.radix)
        angle = 2*np.pi*(output_port-input_port)*q/self.radix
        if self.arm_phase:
            angle += np.asarray(self.arm_phase)
        return self.delay(), 10**(-self.loss_db/20)*np.exp(1j*angle)/self.radix

    def cyclic_response(self, frequencies):
        """Return output minus input shifts [0:r], by carrier. f=1 routes p to p+1."""
        n = np.atleast_1d(frequencies)
        response = np.exp(-2j*np.pi*self.delay()[:,None]*n[None,:])
        if self.arm_phase:
            response *= np.exp(1j*np.asarray(self.arm_phase))[:,None]
        return np.fft.ifft(response, axis=0)*10**(-self.loss_db/20)

    def transfer(self, frequencies):
        cyclic = self.cyclic_response(frequencies)
        port = np.arange(self.radix)
        return cyclic[(port[:,None]-port[None,:]) % self.radix]


def phase_sigma(radix, wrong_to_wanted_db):
    """IID arm phase rms from a specified mean per-wrong-port/right power ratio."""
    c = 10**(wrong_to_wanted_db/10)
    if not 0 < c < 1:
        raise ValueError("Specify a negative dB wrong-to-wanted power ratio.")
    coherence = (1-c)/(1+(radix-1)*c)
    return np.sqrt(-np.log(coherence))


def residue_stages(factors, *, loss_db=0., phase_rms=0., delay_fs=0., pitch_ghz=25., seed=0):
    """Serial zero-residue selectors. Factorization multiplies FSR at each stage."""
    rng = np.random.default_rng(seed)
    stages, stride = [], 1
    for r in factors:
        phase = rng.normal(0., phase_rms, r)
        delay = rng.normal(0., delay_fs * pitch_ghz * 1e-6, r)
        phase -= phase.mean()
        delay -= delay.mean()
        stages.append(Router(r, stride, loss_db, tuple(phase), tuple(delay)))
        stride *= r
    return stages


def selected_paths(stages):
    delays, factors = np.array([0.]), np.array([1.+0.j])
    for stage in stages:
        d, h = stage.paths()
        delays = (delays[:,None]+d[None,:]).ravel()
        factors = (factors[:,None]*h[None,:]).ravel()
    return delays, factors


def selected_response(stages, frequencies):
    response = np.ones(len(frequencies), complex)
    for stage in stages:
        response *= stage.cyclic_response(frequencies)[0]
    return response


def options(stride):
    """Every ordered physical-radix decomposition of a positive residue stride."""
    if stride == 1:
        return [()]
    return [(r,)+tail for r in range(2,9) if stride % r == 0 for tail in options(stride//r)]


def apply_packet(raw, stage, *, wrapper="direct", edge_ps=0., pitch_ghz=25.):
    """Transform a finite [r,time] packet, sampled uniformly for one base period.

    Every Fourier arm takes its physical fractional delay. direct returns a
    2-period record, duplicate returns the protected T window after 3.01dB
    guard splitting, circular uses the exact active time-port wrap with unitary
    extra T storage. edge_ps optionally models finite crossbar switching on
    the circular path. Out-of-aperture power of a direct router remains in the
    returned time record. Fractional delays use spectral interpolation after
    padding, so wrap-around from the numerical window can be checked directly.
    """
    raw = np.asarray(raw)
    r, nt = raw.shape
    if r != stage.radix or wrapper not in ('direct','duplicate','circular'):
        raise ValueError("Unknown packet or wrapper.")
    arms = np.fft.fft(raw, axis=0, norm='ortho')
    phase = np.exp(1j*np.array(stage.arm_phase or (0.,)*r))[:,None]*10**(-stage.loss_db/20)
    arms *= phase
    if wrapper == 'circular':
        freq = np.fft.fftfreq(nt)*nt
        record = np.fft.ifft(np.fft.fft(arms,axis=1) *
                np.exp(-2j*np.pi*stage.delay()[:,None]*freq[None,:]), axis=1)
        if edge_ps:
            # Difference from perfect switching at the boundary of the short
            # and long arm. The wrong temporal period exits the native window.
            t = (np.arange(nt)+.5)/nt
            edge = edge_ps*pitch_ghz/1000
            for q in range(1,r):
                d = stage.delay()[q]
                dist = np.abs((t-d+.5)%1-.5)
                fraction = np.clip(dist/edge+.5, .5, 1.)
                record[q] *= np.sin(fraction*np.pi/2)**2
    else:
        periods = 4
        ext = np.zeros((r, nt*periods), complex)
        ext[:, nt:2*nt] = arms
        if wrapper == 'duplicate':
            ext[:,2*nt:3*nt] = arms
            ext /= np.sqrt(2)
        freq = np.fft.fftfreq(nt*periods)*nt
        whole = np.fft.ifft(np.fft.fft(ext,axis=1) *
                np.exp(-2j*np.pi*stage.delay()[:,None]*freq),axis=1)
        record = whole[:,nt:3*nt] if wrapper == 'direct' else whole[:,2*nt:3*nt]
    return np.fft.ifft(record,axis=0,norm='ortho')


def sanity():
    for r in range(2,9):
        router = Router(r)
        n = np.arange(-r,r+1)
        port = np.arange(r)
        assert np.max(abs(router.transfer(n) -
                      ((port[:,None,None]-port[None,:,None]-n[None,None,:])%r == 0))) < 5e-14
        assert np.max(abs(router.transfer(n).transpose(2,1,0).conj() @
                          router.transfer(n).transpose(2,0,1) - np.eye(r))) < 5e-14
    for stride in range(2,65):
        n = np.arange(-2*stride,2*stride+1)
        for factors in options(stride):
            stages=residue_stages(factors)
            h=selected_response(stages,n)
            assert np.max(abs(h-(n%stride==0))) < 8e-14
    rg = np.random.default_rng(33)
    r, nt = 8, 128
    x = rg.normal(size=(r,nt))+1j*rg.normal(size=(r,nt))
    circular = apply_packet(x, Router(r), wrapper='circular')
    duplicate = apply_packet(x, Router(r), wrapper='duplicate')
    direct = apply_packet(x, Router(r))
    assert np.max(abs(circular-np.sqrt(2)*duplicate))<1e-12
    assert np.max(abs(circular-direct[:,:nt]-direct[:,nt:]))<1e-12
    assert abs(np.linalg.norm(circular)-np.linalg.norm(x))<1e-11
    print("All cyclic permutations, cascaded residue selectors and finite packet handoffs passed.")


if __name__ == '__main__':
    sanity()
