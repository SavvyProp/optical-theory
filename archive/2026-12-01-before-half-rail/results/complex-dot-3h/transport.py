"""Field propagation through the residue interleaver and dispersive passive delays."""
import numpy as np
from guide_search import T


def interleave(wave,residue,fold,fs,phase,delay_fs,word=T):
    if fold==1:return wave
    dst=np.zeros_like(wave)
    for arm in range(fold):
        pos=2*arm/(fold-1)-1
        delay=arm*fs//fold
        error=pos*delay_fs/1000
        shift=np.roll(wave,delay,axis=-1)
        if delay:shift[...,:delay]=0.
        if error:
            shift=np.fft.ifft(np.fft.fft(shift,axis=-1)*np.exp(-2j*np.pi*np.fft.fftfreq(shift.shape[-1])*error*fs/word),axis=-1)
        attenuation=10**(-delay/fs*word*.299792458/2.2*.036/200)
        dst+=shift*np.exp(2j*np.pi*residue*arm/fold+1j*pos*phase)*attenuation/fold
    return dst


def disperse(wave,fs,slots,beta,length,word=T):
    if not beta or not np.any(length):return wave
    omega=2*np.pi*(np.fft.fftfreq(wave.shape[-1],1/fs)-(slots-1)/2)/word
    return np.fft.ifft(np.fft.fft(wave,axis=-1)*np.exp(.5j*1e-6*beta*np.asarray(length)[...,None]*omega**2),axis=-1)
