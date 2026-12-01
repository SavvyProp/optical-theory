"""Normalized finite-delay receiver; counted passive common-mux loss is external."""
import numpy as np
from bus import F, to_spectrum, to_time


def normalized_delay_response(word_length, periods, native_samples, taps_per_word):
    # An impulse train with uniformly separated delays and equal amplitude taps.
    # Its DC transfer is 1. The physical passive DFT/header insertion in the
    # layout ledger is charged separately, once, to all paths.
    taps=round(word_length*taps_per_word)
    if taps<1 or abs(taps/taps_per_word-word_length)>1e-10:
        raise ValueError("FIR width times tap density must be an integer.")
    bins=np.fft.fftfreq(periods*native_samples)*native_samples
    x=bins/taps_per_word
    x-=np.rint(x)
    return np.sinc(taps*x)/np.sinc(x)*np.exp(-1j*np.pi*(taps-1)*x)


def receiver_covectors(config, window, layout, offsets):
    """Covector on the padded output spectrum for each desired final word tooth."""
    m,b=window.per_word,window.periods
    n=m*b
    k=layout['k']
    out_modes=k[:,0,None]+np.asarray(offsets)[None,:]
    valid=(out_modes>=0)&(out_modes<F)
    read0=m+round(window.release_start_words*m)
    read=read0+np.arange(m)
    read_t=np.arange(m)/m
    u=(np.arange(n)-m)/m
    tap_density=window.mux_taps or m
    width=window.average_words if window.mux_taps else round(window.average_words*m)/m
    transfer=normalized_delay_response(width,b,m,tap_density)
    received=np.zeros((len(offsets),len(k),n),complex)
    for d in range(config.rows):
        carrier=k[:,d]-F//2
        carrier_wave=np.exp(2j*np.pi*carrier[:,None]*(u+window.registration_words))
        for ri,off in enumerate(offsets):
            out=np.zeros(n,complex)
            out[read]=np.exp(2j*np.pi*(off-d)*read_t)/m
            back=to_time(to_spectrum(out)*transfer.conj())
            received[ri]+=back[None,:]*carrier_wave
    received*=valid.T[:,:,None]
    return np.fft.fft(received,axis=-1),out_modes,valid
