"""Masked circular convolution in an ordinary, non-wrapping SFG waveguide.

Both raw spectral bands enter a dual-tone homodyne. Their opposite LO signs
implement the wrap after all physical nonlinear propagation. Each pump visit
has n complex teeth and there are n/2 visits in a signed-real n-square tile.
"""
from functools import lru_cache
from math import sqrt

import numpy as np


def tile_pumps(target):
    n = len(target)
    j = np.arange(n)
    diagonal = target[(j[:,None]+j[None,:])%n,j[None,:]]
    # +theta Fourier analysis and -theta input mask give a real synthesis
    # with half the modes. The pump ramp implements the input mask at readout.
    ramps = np.exp(2j*np.pi*np.outer(np.arange(n//2)+.5,j)/n)
    return (2/n)*(ramps@diagonal.T)*ramps, ramps.conj()


@lru_cache(maxsize=32)
def program(wbytes,n,sign_method):
    from search_hankel import _input_signs
    w = np.frombuffer(wbytes,dtype=np.float64).reshape(128,128)
    signs = _input_signs(sign_method)
    w = w*signs
    blocks,slots=128//n,n//2
    pumps = np.empty((blocks,64,n),complex)
    for col in range(blocks):
        for row in range(blocks):
            tile = w[row*n:(row+1)*n,col*n:(col+1)*n]
            pumps[col,row*slots:(row+1)*slots],rotations = tile_pumps(tile)
    np.testing.assert_allclose(np.sum(abs(pumps)**2),2*np.linalg.norm(w)**2/n,rtol=1e-12)
    return pumps,rotations,signs


def fold(bins,n):
    lower = bins[:,:n]
    upper = np.zeros_like(lower)
    upper[:,:-1] = bins[:,n:2*n-1]
    # For half-integer masks, crossing n adds exactly pi mod 2*pi.
    return lower-upper, lower+upper


@lru_cache(maxsize=24)
def certificate(n,carry):
    rng = np.random.default_rng(874+n)
    w = rng.normal(size=(n,n))
    pumps,rotation = tile_pumps(w)
    slots,samples = n//2,4*n
    shift = samples//n
    window = samples+(slots-1)*shift
    t = np.arange(window)%samples
    basis = (np.fft.ifft(np.eye(n),n=samples)*samples)[:,t]
    actual = np.zeros((n,n),complex)
    for k,p in enumerate(pumps):
        if k%carry==0:
            stored = np.zeros_like(basis)
        stored += basis*(np.fft.ifft(p,n=samples)*samples)[t]
        if (k+1)%carry==0:
            start = (slots-1-k)*shift
            bins = np.fft.fft(stored[:,start:start+samples])/samples
            measured,_ = fold(bins,n)
            actual += measured*rotation[-1]
        else:
            stored[:,:-shift] = stored[:,shift:]
            stored[:,-shift:] = 0.
    error = float(np.max(abs(actual.real-w.T)))
    if error>1e-10:
        raise ArithmeticError(f"Circular all-basis reconstruction error {error:g}")
    return error


def observe(z,d,b,rng,phase,perpendicular):
    # Both frequency bands land on the same differential photodiodes. The LO
    # sees one normalized superposition; light in its orthogonal partner still
    # contributes Poisson noise. Cross beats average over the 20 ps read.
    signal = sqrt(b.signal)*z*np.exp(-1j*np.deg2rad(phase))
    background = b.signal*abs(perpendicular)**2
    ref = sqrt(b.reference)
    shape = (48,*signal.shape)
    plus = rng.poisson((abs(ref+signal)**2+background)/2,shape)
    minus = rng.poisson((abs(ref-signal)**2+background)/2,shape)
    v = 2*1.380649e-23*300*d.reset_cap_ff*1e-15/(1.602176634e-19)**2+d.receiver_electrons_rms**2
    return (plus-minus+rng.normal(0,sqrt(v),shape))/(2*ref*sqrt(b.signal))


def propose(rng,parent=None):
    axes = dict(width=[32,64,128],reuse=[8,16,32,64],stages=[2,4,8,16],carry=[1,4,8,16,32,64],
                rate=[.25,.5,1.],slope=[1.,2.,4.,8.],read_rms=[.055,.065,.075,.085,.095],
                pump_scale=[.5,.75,1.,1.25],signs=["random","golay"],clip=[3.,4.],
                input_headroom=[sqrt(3),3.],output_signs=["none","golay"],lock=["passive","pilot"])
    c = dict(parent) if parent else {}
    for k in (axes if not c else [str(rng.choice(list(axes)))]):
        c[k] = rng.choice(axes[k]).item()
    return dict(c,cyclic=True,kind="masked")


def evaluate(c,seed):
    from search_hankel import masked_evaluate
    return masked_evaluate(c,seed,False)


def validate(c,seed):
    from search_hankel import masked_evaluate
    return masked_evaluate(c,seed,True)
