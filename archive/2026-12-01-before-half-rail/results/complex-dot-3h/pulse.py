"""Orthogonal carrier modes with an optional power-complementary edge taper."""
import numpy as np


def envelope(u,roll):
    if not 0<=roll<=1:raise ValueError('Edge roll is a fraction of one word.')
    if not roll:return ((u>=0)&(u<1)).astype(float)
    ramp=np.clip((abs(u-.5)-(1-roll)/2)/roll,0,1)
    return np.cos(.5*np.pi*ramp)


def synthesize(spectrum,fs,roll=0.):
    u=np.arange(3*fs)/fs-1
    return np.tile(np.fft.ifft(spectrum,n=fs,axis=-1)*fs,3)*envelope(u,roll)


def analyze(waves,slots,roll=0.):
    fs=waves.shape[-1]//3
    g=envelope(np.arange(3*fs)/fs-1,roll)
    projected=(waves*g).reshape(*waves.shape[:-1],3,fs).sum(axis=-2)
    return np.fft.fft(projected,axis=-1)[...,:slots]/fs
