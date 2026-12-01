"""Synthesize a passive two-port sideband filter from directional couplers and delays."""
from functools import lru_cache
import numpy as np
from scipy.signal import remez,minimum_phase,freqz


@lru_cache(maxsize=128)
def lattice(slots,gap,ntaps):
    fsr=4*slots
    half=(slots-1)/2
    passed=half+2
    stopped=half+2*gap-2
    h=remez(ntaps,[0,passed,stopped,fsr/2],[1,0],weight=[1,1.5],fs=fsr)
    _,hh=freqz(h,worN=16384)
    h*=.996/max(abs(hh))
    power=-np.correlate(h,h,mode='full');power[len(h)-1]+=1.
    # Fejer-Riesz spectral factor for the complementary output of the filter.
    c=minimum_phase(power,method='homomorphic',n_fft=65536,half=True)
    v=np.stack((h,c))
    rotations=[]
    for _ in range(len(h)-1):
        angle=np.arctan2(v[1,0],v[0,0]);rotations.append(angle)
        co,si=np.cos(angle),np.sin(angle)
        right=np.array([[co,si],[-si,co]])@v
        if max(abs(right[1,0]),abs(right[0,-1]))>2e-4:raise ValueError('Failed lossless lattice factorization.')
        v=np.stack((right[0,:-1],right[1,1:]))
    rotations.append(np.arctan2(v[1,0],v[0,0]))
    angles=np.array(rotations)
    theta=np.linspace(-np.pi,np.pi,4097)
    realized=complement(angles,theta)
    control=np.exp(-1j*theta[:,None]*np.arange(len(h)))@h
    if max(abs(realized[0]-control))>5e-4:raise ValueError('Coupler network failed its FIR transfer.')
    return angles


def complement(angles,theta):
    low=np.full(theta.shape,np.cos(angles[-1]),complex)
    high=np.full(theta.shape,np.sin(angles[-1]),complex)
    delay=np.exp(-1j*theta)
    for angle in angles[-2::-1]:
        c,s=np.cos(angle),np.sin(angle)
        low,high=c*low-s*delay*high,s*low+c*delay*high
    return low,high


def sideband_filter(f,slots,gap,ntaps):
    theta=2*np.pi*(f-(slots-1)/2)/(4*slots)
    out,_=complement(lattice(slots,gap,ntaps),theta)
    # Remove the common group delay with a fixed arrival-time adjustment.
    return out*np.exp(.5j*theta*(ntaps-1))
